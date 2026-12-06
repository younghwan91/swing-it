# `src/swing_it/book/risk.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 57줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 6단계 위험모델을 북에서 쓰는 도우미다. 모듈 docstring(1행): "부분 모델과 능동위험. 모델 빌드는 :mod:`swing_it.book.riskmodel`, 값은 core ``build_risk_model`` 이 만든다."

- 위험모델 튜플 `(idx, X, F, D, names)`(일 단위, `idx` = 전체 패널 행 번호)에서 필요한 종목만 골라 지평 h 로 늘린 `Sub` 를 만든다.
- 능동위험 `√(yᵀFy + Σ d_i² D_i)`(y = Xᵀd), 팩터 몫, 큰 노출 셋을 계산한다. R 북의 사전 위험(`accounting._r_exante`), O 북의 λ 맞춤 목표(`optimized.o_target`), 팩터 몫 경보(20%)가 모두 이 함수들을 쓴다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `VAR_TOL` | 상수 | `1e-12` | — | 9 |
| `Sub` | dataclass | `Sub(X: ndarray n×K, F: ndarray K×K, D: ndarray n, names: list)` | — | 13 |
| `sub_model` | 함수 | `(model: tuple(idx, X, F, D, names), rows: ndarray[int], h: int)` → `Sub` | `ValueError`: h ≤ 0, `idx`·`rows` 가 정수 아님. `KeyError`: 모델에 없는 행 | 22 |
| `active_risk` | 함수 | `(sub: Sub, d: ndarray n)` → `float` (지평 단위 표준편차) | `ValueError`: 분산 < −1e-12 | 36 |
| `factor_share` | 함수 | `(sub: Sub, d: ndarray n)` → `float` ∈ [0,1] 또는 NaN | — | 44 |
| `top_exposures` | 함수 | `(sub: Sub, d: ndarray n, k: int = 3)` → `list[(팩터 이름, 노출)]` | — | 52 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: `ctx.models[t]`(`riskmodel.build_models` 결과). `X` 는 `[1, 업종 더미, 스타일]` 노출(asof 열), `F` 는 일 단위 팩터 공분산, `D` 는 일 단위 특이분산(core `build_risk_model` docstring). `rows` 는 행 번호, `d` 는 능동 비중(포트폴리오 − 벤치).
- 처리:
  1. `sub_model`(22~33): h > 0 확인 → `idx`·`rows` 가 정수 dtype 인지 확인(28~30) → 행 번호 → 모델 내 위치 사전(31) → 위치 배열 `p`(32) → `Sub(X[p], h·F, h·D[p], names)`(33).
  2. `active_risk`(36~41): `y = Xᵀd`, `var = yᵀFy + (d²)ᵀD`. `var < −1e-12` 면 예외, 아니면 `√max(var, 0)`.
  3. `factor_share`(44~49): `yᵀFy / (yᵀFy + Σd²D)`. 분모 0 이면 NaN.
  4. `top_exposures`(52~57): `|y_j|·√F_jj` 내림차순 상위 k 개 `(names[j], y_j)`.
- 출력: 숫자와 `Sub`. 부수효과 없음.

```
models[t] = (idx, X, F, D, names)   rows(행 번호)
        │                              │
        └──────> sub_model(h) <────────┘
                    │  X[p], h·F, h·D[p]
                    v
         d = w − b ─> active_risk / factor_share / top_exposures
```

## 4. 의존 관계

- import: `dataclasses`, `numpy`.
- 쓰는 곳(grep, 실제 import 5곳):
  - `src/swing_it/book/accounting.py:13` — `_r_exante`(37~42행).
  - `src/swing_it/book/optimized.py:18` — `o_target`(171·200·214~217행).
  - `research/experiments/pead_optimizer_b.py:59`, `research/experiments/pead_optimizer_c0.py:39`(`Sub`).
  - `tests/test_book_units.py:23`.

## 5. 함수별 심층 리뷰

### `Sub` (12~19행)

- 행렬은 "지평 단위"다(14행). 같은 `Sub` 를 다른 지평으로 다시 쓰면 안 된다. `optimized.o_target` 는 h_alpha(60) 지평 `Sub` 로 풀고, 보고용 20일 위험은 `√(step/h_alpha)` 를 곱해 되돌린다(`optimized.py:214`).

### `sub_model(model, rows, h)` (22~33행)

- 지평 확장: `F → h·F`, `D → h·D`. 일수익이 독립·동분포라는 가정의 √h 규칙이다. core 모델이 Newey-West 래그(`nw_lags=2`)로 F 를 추정했으니 F 자체에는 자기상관 보정이 일부 들어 있다. 특이수익의 자기상관은 반영하지 않는다.
- 정수 검사(28~30): `int("005930")` 이 5930 이 되어 다른 행을 집는 사고를 막는다. 주석이 이유를 적는다. `rows` 가 빈 배열이면 dtype 이 float 이어도 통과한다(`arr.size` 조건). 빈 `Sub` 가 나온다.
- 모델에 없는 행이면 32행 `pos[int(r)]` 에서 `KeyError(행 번호)` 가 난다. 호출자 쪽 계약은 이렇다: `_r_exante` 는 `in_u`(모델 종목)로 거른 행만 넘긴다(`accounting.py:36`). `o_target` 은 `P = el ∪ (보유 ∩ U_t ∩ 생존)` 을 넘긴다. `el` 이 모델 종목 안에 있어야 한다. `rank_band_eligible` 경로는 `in_u` 를 거치니 맞다. 주입 `universe(t)` 가 U_t 밖 종목을 주면 `KeyError` 로 멈춘다(조용히 틀리지는 않는다).
- `names` 는 팩터 이름이다(종목 이름이 아니다). `top_exposures` 가 쓴다.

### `active_risk(sub, d)` (36~41행)

- 음의 분산 처리: `F` 가 양반정치가 아니면 큰 음수가 나온다. 0 으로 자르면 "공짜 위험"이 된다고 보고 예외를 던진다(40행). 반올림 수준(≥ −1e-12)만 0 으로 자른다.
- 경계값: `d` 가 0 벡터면 0. `d` 에 NaN 이 있으면 결과가 NaN 이다. `NaN < −1e-12` 가 False 라 예외 없이 `√max(NaN, 0)` 이 된다. `max(NaN, 0.0)` 은 파이썬에서 NaN 을 돌려주므로 NaN 이 나온다. 호출자 `d` 는 유한한 비중 차이라 실제로는 생기지 않는다.

### `factor_share(sub, d)` (44~49행)

- 지평 배수와 무관하다(docstring 45행, 분자·분모 모두 h 배).
- 분모 0(능동 0) → NaN. `metrics.book_summary` 는 `nanquantile` 로 이 NaN 을 건너뛴다.

### `top_exposures(sub, d, k=3)` (52~57행)

- 크기 = `|y_j|·√F_jj`, 즉 팩터 j 가 능동 위험에 주는 표준편차 기여의 대각 근사다. 공분산 항은 무시한다. 경보 보고용이라 충분하다.
- `np.clip(diag(F), 0, None)` 으로 음의 대각을 0 으로 다룬다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/book/risk.py:33` | 지평 확장이 `h·F`, `h·D`(√h 규칙)다. 특이수익의 자기상관과 h=60 동안의 노출 변화는 반영하지 않는다. 사전 위험 대 실현 위험 비(`realized_over_exante`, `metrics.py:109`)가 이 가정의 점검 지표다. | 보고에서 그 비율을 함께 읽는다. 코드 변경은 필요 없다. |
| 2 | Info | `src/swing_it/book/risk.py:28-29` | 정수 검사는 비어 있지 않은 배열에만 걸린다. 빈 float 배열은 통과해 빈 `Sub` 를 만든다. 결과가 바뀌는 경로는 없다. | 현행 유지. |

Low 이상 발견은 없다.

## 7. 테스트 커버리지

- `tests/test_book_units.py:473` `test_sub_model_maps_rows_and_scales_by_horizon`, `:481` `test_sub_model_refuses_a_non_positive_horizon`, `:486` `test_sub_model_refuses_code_strings_where_row_numbers_belong`, `:495` `test_sub_model_says_which_row_is_missing`.
- `tests/test_book_units.py:500` `test_active_risk_refuses_a_really_negative_variance_but_tolerates_rounding`.
- `tests/test_pead_optimizer_b.py:207` `test_optimized_book_constraints_and_lambda_match` — O 북 안에서 간접 사용.
- 덮지 않는 것: `factor_share` 의 분모 0, `top_exposures` 의 순서(골든 시험 `tests/test_pead_optimizer_book_golden.py:162` 가 O 기록 전체로 간접 덮는다).
