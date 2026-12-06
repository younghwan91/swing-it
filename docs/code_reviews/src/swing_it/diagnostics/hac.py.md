# `src/swing_it/diagnostics/hac.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 52줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

OLS 와 Newey-West(HAC) 표준오차를 계산한다(docstring 1행: "팩터 회귀 알파의 HAC t, 스텝 수익의 HAC t. numpy 만 쓴다").
파이프라인 9단계(백테스트)의 정식 함수다. `stages.STAGE_FUNCTIONS[Stage.BACKTEST]` 에 `diagnostics/hac.py::ols_hac` 가 있다
(`src/swing_it/pipeline/stages.py:79`). 레포 CLAUDE.md 의 연구 규율 "널 = 같은 메뉴의 무작위 설정 + **팩터 회귀 알파 t>2**"의 t 를 이
함수가 만든다. `src/swing_it/book/nulls.py:4` 도 "이 널만으로 알파를 주장하지 않는다. 팩터 회귀(`ols_hac`)와 함께 쓴다"고 적었다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `NW_LAG` | 상수 `int` | 2 | — | 7 |
| `ols_hac` | 함수 | `(y, X, lag: int=NW_LAG) → dict{n, alpha, t_alpha, beta: list, t_beta: list, r2}` | `ValueError`(`len(y)=0` 일 때 reshape, X 원소 수가 len(y) 의 배수가 아닐 때) | 10–38 |
| `nw_t_rows` | 함수 | `(X: np.ndarray, lag: int=NW_LAG) → np.ndarray`(행별 t) | — | 41–52 |

비공개 헬퍼는 없다.

## 3. 데이터 흐름

- 입력:
  - `ols_hac` — `y` 는 길이 n 의 수익(예: 북 순수익 `m["net"]`), `X` 는 n × p 팩터 수익 행렬. **상수 열은 넣지 않는다**(13행).
    대표 호출자 `research/experiments/pead_optimizer_b_report.py:152` 는 `m[list(FACTOR_NAMES)].to_numpy()` 를 넘긴다.
  - `nw_t_rows` — 행마다 한 계열인 2차원 배열(경로 × 시점). `pead_optimizer_b_report.py:284` 는 부트스트랩 경로 앞 K 개를 넘긴다.
- 처리 — `ols_hac`:
  1. `X.reshape(len(y), -1)`(16). 1차원 X 는 한 열이 된다.
  2. y 와 X 의 모든 열이 유한한 행만 남긴다(17–18). **행 삭제는 시간 간격을 무시한다.** 빠진 행 앞뒤가 HAC 시차 계산에서 인접한
     것으로 취급된다.
  3. 상수 열을 붙여 Z(n × (p+1))를 만든다(19). `n < p + lag + 2` 면 NaN 결과(21–23).
  4. `b = pinv(Z'Z) Z'y`, 잔차 e, 점수 `u = Z·e`, `S = u'u + Σ_{k=1..lag} (1 − k/(lag+1)) (G_k + G_k')`(24–31). Bartlett 가중이다.
  5. `V = (Z'Z)^-1 S (Z'Z)^-1`, `se = sqrt(clip(diag V, 0))`, `t = b/se`(se=0 이면 NaN)(32–35).
  6. `r2 = 1 − e'e / Σ(y−ȳ)²`(36–38).
- 처리 — `nw_t_rows`: 행마다 평균 μ, 편차 d, `var = (Σd²)/n + 2Σ_k w_k (Σ d_t d_{t−k})/n`, `se = sqrt(clip(var)/n)`, `t = μ/se`(43–52).
- 출력: 파이썬 스칼라 dict, 또는 float64 배열. 부수효과는 없다.

```
y(n), X(n×p) ─reshape·유한행─▶ Z=[1|X] ─pinv OLS─▶ b, e ─Bartlett(lag) 샌드위치─▶ se ─▶ {alpha, t_alpha, beta, t_beta, r2, n}
X(행=경로, 열=시점) ─행별 평균·Bartlett 분산─▶ t 배열
```

## 4. 의존 관계

- import: `numpy` 만 쓴다(5). 다만 `swing_it.diagnostics.hac` 를 import 하면 패키지 `__init__.py` 가 먼저 실행되어 krx-quant-core 를
  불러온다(Info, `__init__.py.md` 참고).
- 쓰는 곳(grep):
  - `research/experiments/pead_optimizer_b_report.py:23`(`NW_LAG, nw_t_rows, ols_hac` 재수출, 26행 `__all__`), 호출은 152행, 284행.
  - `research/experiments/ml_forecast_book.py:218`(`BR.ols_hac`, `BR` = `pead_optimizer_b_report`).
  - `examples/pipeline_rank_book.py:25,111`.
  - 시험: `tests/test_pead_optimizer_book_golden.py:31`, `tests/test_ic_validation.py:8,69`, `tests/test_pead_optimizer_b_report.py:29-45`
    (`BR.ols_hac` 경유), `tests/golden/make_pead_b_golden.py:86-87`.
  - `src/swing_it/pipeline/stages.py:79`(표), `src/swing_it/book/nulls.py:4`(docstring).
- **중복 구현:** `research/experiments/smallcap_lib.py:477` 에 같은 식의 `ols_hac`(기본 lag 3, `t_beta`·`r2` 없음)가 따로 있다. 478행
  docstring 은 "pipeline-modules 브랜치는 미머지라 옮겼다"고 한다. 그 브랜치는 이제 main 에 있다. `thinband_s9.py:106-107` 과
  `smallcap_s4.py:148-149` 가 이 사본을 쓴다.

## 5. 함수별 심층 리뷰

### `ols_hac` (10–38)
- 자유도 보정이 없다(11행, 작은 표본 보정 없음). 상수만 있으면 core `newey_west_t` 와 같다는 주장은
  `tests/test_pead_optimizer_b_report.py:29` 가 확인한다. 계산으로도 맞다. Z'Z = n, S = n·var_core 이므로 V = var_core/n 이다.
  표본 문턱(`n < p + lag + 2`)도 p=1 일 때 core 의 `n < lag + 2` 와 같다.
- **(Low) 방향 오류를 잡지 못한다.** `X.reshape(len(y), -1)`(16)은 p × n 으로 전치된 행렬을 받아도 오류 없이 n × p 로 **원소 순서를 섞어**
  만든다. 전치가 아니다. 지금 호출자는 모두 n × p(DataFrame `.to_numpy()` 또는 `column_stack`)를 넘긴다. 그래도 `X.shape[0] == len(y)`
  를 확인하면 이 부류의 실수가 원천 차단된다.
- `len(y) = 0` 이면 `np.asarray(X).reshape(0, -1)` 이 `ValueError` 를 던진다(Info). 빈 입력에서 NaN dict 가 아니라 예외가 난다.
- `pinv` 를 쓰므로 공선성이 있는 팩터에서도 조용히 최소 노름 해를 낸다. 그때 개별 β·t 는 의미가 없다(Info).
- 유한하지 않은 행을 빼면 시간 인접성이 깨진다. 월간·일간 수익에서 결측이 드문 한 영향은 작다(Info).
- `r2` 는 상수 포함 모형의 결정계수다. SST=0 이면 NaN 이다.

### `nw_t_rows` (41–52)
- docstring(42행)은 "행마다 core `newey_west_t` 의 t"라고 한다. 그러나 두 가지가 다르다(Low).
  1. core 는 비유한 값을 먼저 버린다(`krx_quant_core/stats/metrics.py:79-80`). 이 함수는 그대로 계산해 행에 NaN 이 하나라도 있으면 t 가
     NaN 이 된다.
  2. core 는 `n < lag + 2` 면 NaN 이다(`metrics.py:82-83`). 이 함수는 표본 문턱이 없다. 열 수가 lag 이하이면 `d[:, k:]` 가 빈 배열이 되어
     그 시차 항이 0 이 되고, 유한한 t 를 낸다.
  호출자 `pead_optimizer_b_report.max_ratio` 는 NaN t 를 `-inf` 로 바꾸므로(285행) 첫 번째 차이는 보수적으로 작동한다. 두 번째 차이는
  `OBF_LOOKS` 의 K 가 lag+2 보다 작을 때만 생긴다.
- 분산이 음수로 나오면(Bartlett 가중으로는 드물다) 0 으로 자르고 se=0 → NaN 이다(50–52).
- `tests/test_ic_validation.py:69` 가 `ic_summary` 의 `nw_t`(core `newey_west_t` 경유, `src/swing_it/validation/ic.py:117`)와 이 함수의
  값이 같은지 본다. 유한하고 충분히 긴 입력에서만 본다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/diagnostics/hac.py:16` | `reshape(len(y), -1)` 이 p × n 으로 잘못 넘긴 X 를 오류 없이 섞는다 | `X.ndim==2 and X.shape[0]==len(y)` 확인 |
| 2 | Low | `src/swing_it/diagnostics/hac.py:41-52` | "core `newey_west_t` 와 같다"는 docstring 과 달리 비유한 값을 거르지 않고 표본 문턱도 없다 | 행별 유한 필터와 `n < lag+2` → NaN 추가, 또는 docstring 정정 |
| 3 | Info | `research/experiments/smallcap_lib.py:477-478` | 같은 식의 사본이 낡은 사유("미머지")로 남아 thinband·smallcap 러너가 쓴다 | 정본 import 로 바꾸거나(결과 동일 확인) 사유 주석 갱신 |
| 4 | Info | `src/swing_it/diagnostics/hac.py:15-16` | 빈 `y` 에서 NaN dict 가 아니라 `ValueError` 다 | 빈 입력 조기 반환 |

## 7. 테스트 커버리지

- `tests/test_pead_optimizer_b_report.py:29`(상수만 = core NW), `:36`(α·β 복원, 결측 행 제거) — `BR.ols_hac` 는 이 모듈의 재수출이다.
- `tests/test_ic_validation.py:69` — `nw_t_rows` 와 core NW t 의 일치(lag 20).
- `tests/test_pead_optimizer_book_golden.py:31` — 골든 값 회귀(`tests/golden/make_pead_b_golden.py:86-87` 이 만든 값).
- 덮지 않는 경로: 전치된 X, 빈 y, `nw_t_rows` 의 NaN 행과 짧은 행, 공선 팩터.
