# `src/swing_it/book/seam.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 103줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 6단계 입력 정제다. `daily_bars_adjusted`(수정주가 표)의 "이음매"(수정 계수가 잘못 이어진 날)를 찾아 그 날 수익을 버린다. 모듈 docstring(1~9행):

- 정정 PO-2.1: 수정 종가 비 ρ_adj 와 원 종가 비 ρ_raw 가 20% 넘게 어긋나는데 그 사이에 `corporate_actions` 사건이 없으면 이음매로 보고 그 수익 셀을 NaN 으로 만든다. 예: 025620 2021-07-29 수정 1780→29179, 원 1780→1810.
- 정정 PO-3.3: 두 번째 원천(`supply_demand` 종가)은 거래정지 중 종가가 멈춰 있어 재개일의 실제 움직임을 이음매로 오판한다(221610 −13.6% 등). `secondary_min_abs_ret` 를 주면 두 번째 이후 원천 근거 셀은 |수정 수익| 이 그 값을 넘을 때만 이음매로 본다.
- numpy·pandas 만 쓴다(1행). DB 는 `riskmodel.load_guarded` 가 `storage.read_seam_sources` 로 읽어 넘긴다.

이 가드의 결과(`close_f`)가 북의 `Ctx.C` 가 된다(`context.py:23` 주석 "수정 종가(이음매 가드 뒤)"). 따라서 이음매 처리는 위험모델뿐 아니라 북의 체결 가격·보유 수익에도 직접 들어간다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `THRESHOLD` | 상수 | `0.2` | — | 18 |
| `seam_guard` | 함수 | `(codes: ndarray N, dates: DatetimeIndex T, ret: ndarray N×T, close: ndarray N×T, raw_sources: list[ndarray N×T], events: DataFrame[code, date], thr: float = 0.2, secondary_min_abs_ret: float \| None = None)` → `(ret_f, close_f, seam: ndarray[bool], info: dict)` | `events` 에 `code`·`date` 열이 없으면 pandas `KeyError` | 21 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력
  - `ret`: core `load_risk_inputs` 의 일수익 `ret[:, d] = close[:, d] / close[:, d−1] − 1`(core `data/risk_inputs.py` 의 `ret[:, 1:] = close[:, 1:] / close[:, :-1] − 1`). 전날 종가가 NaN 이면(거래정지) 그날 수익도 NaN 이다.
  - `close`: `daily_bars_adjusted` 수정 종가.
  - `raw_sources`: 우선순위 순 원 종가 패널. `storage.read_seam_sources`(`storage.py:504-531`)가 `[daily_bars_raw.close (> 0), |supply_demand.close| (≠ 0)]` 를 `[dates[0], end]` 로 읽는다.
  - `events`: `corporate_actions` 의 `(code, date)`, 종류 불문.
- 처리
  1. ρ_raw 채우기(40~51): 원천마다 `pair = src[d]/src[d−1]`. 두 날 모두 양수·유한한 칸만 쓴다. 이미 앞 원천으로 채운 칸은 건드리지 않는다(48행 `isnan(rho_raw)`). 원천을 날짜 사이에 섞지 않는다. 한 셀의 ρ_raw 는 한 원천의 두 날 값이다. 어느 원천인지 `src_id` 에 적는다.
  2. 사건 설명(52~58): 사건 날짜를 `dates.searchsorted(side="left")` 로 "그 날짜 이상인 첫 거래일 열"로 옮긴다. 그 셀(열 d⁻ < 날짜 ≤ d)을 설명된 것으로 표시한다. 패널 밖 코드·첫 열·마지막 뒤 날짜는 버린다(57).
  3. 판정(59~70): `fin` = ρ_adj 유한·양수. `det` = `fin` ∧ ρ_raw 유한. `dev = |ρ_adj/ρ_raw − 1|`. `big = det ∧ dev > thr`. `cand = big ∧ ~explained`. `secondary_min_abs_ret` 가 있으면 첫 원천 근거 셀이거나 |ret| 가 그 값을 넘는 셀만 이음매다. 나머지는 `kept_secondary` 로 남긴다.
  4. 수정(71~74): `ret_f[seam] = NaN`. `close_f = close · exp(−cumsum(log ρ_adj at seam))`. 이음매 날의 수정 비를 걷어내 그 날 수익을 0 으로 잇는다. 이후 모든 날의 수준이 1/ρ_adj 배가 된다.
  5. 보고(75~102): 판정 가능·불가 셀 수, 설명된 큰 편차 수, 이음매 수·코드 수·상위 날짜·코드, 큰 셀 30개, 원천별 수.
- 출력: 새 배열 3개와 보고 사전. 입력 배열은 바꾸지 않는다(`ret.copy()`, 새 `close_f`). 부수효과 없음.

```
close_adj ─> ret = close[d]/close[d−1] − 1 ─> ρ_adj = 1 + ret
raw_sources[0..] ─> ρ_raw (첫 원천 우선, 날짜 사이 섞지 않음), src_id
events(code,date) ─searchsorted─> explained[i, d]
        │
        v
 big = |ρ_adj/ρ_raw − 1| > 0.2 (판정 가능 셀),  cand = big ∧ ~explained
 seam = cand ∧ (src_id==0 ∨ |ret| > secondary_min_abs_ret)
        │
        ├─> ret_f[seam] = NaN                     ──> 위험모델·trailing_vol
        └─> close_f = close·exp(−Σ log ρ_adj[seam]) ──> Ctx.C → 북 체결·보유 수익
```

## 4. 의존 관계

- import: `collections.Counter`, `numpy`, `pandas`.
- 쓰는 곳(grep, 3곳):
  - `src/swing_it/book/riskmodel.py:19` — `load_guarded`(34행).
  - `research/experiments/pead_optimizer_seam.py:5` — 끝난 러너용 재수출(1행 docstring).
  - `tests/test_pead_optimizer_seam.py:8`.

## 5. 함수별 심층 리뷰

### `seam_guard(...)` (21~103행)

- **판정 범위의 공백 — 종가 공백을 건넌 이음매**: `fin` 은 ρ_adj 가 유한해야 한다(59). `ret` 은 전날 종가가 NaN 이면 NaN 이다. 그래서 종가가 비어 있던 구간 바로 뒤 첫 날의 수정 비는 판정 대상이 아니다. `und`(판정 불가 집계, 75)에도 들어가지 않는다. 그런데 북은 `Cff`(앞 채움)로 공백 전 종가와 공백 뒤 종가를 바로 잇는다(`accounting.py:198`). 거래정지일이 패널에서 어떻게 표현되는지에 따라 영향이 갈린다. 정지일에도 종가(멈춘 값)가 있고 거래대금만 0 이면 `ret` 이 이어져 이 공백은 생기지 않는다. 엔진이 `tv_won > 0` 을 따로 보는 것(`accounting.py:148`)은 그런 표현을 전제한 것으로 보인다. 정지일 행이 아예 없으면(종가 NaN) 감자·병합처럼 정지 중에 일어나는 수정이 사건 기록 없이 잘못 이어질 때 가드가 보지 못한다. 확인 필요: `daily_bars_adjusted` 의 정지일 표현과, 종가 공백을 건넌 ρ_adj·ρ_raw 차의 실데이터 발생 수.
- **사건 날짜 맞춤**: 사건이 셀 (i, d) 하나만 설명한다. 수정표가 사건 날짜와 하루 어긋나게 계수를 적용하면(기준일·권리락일 차이 등), 실제 이음매 날은 설명되지 않아 정상 수정이 이음매로 처리된다. 그 날 수익이 0 으로 바뀐다. 확인 필요: `corporate_actions.date` 의 의미(권리락일인지 공시일인지)와 수정표 적용일의 일치. `info["cells_big_dev_explained_kept"]` 와 `seam_top_codes` 로 점검할 수 있다.
- **수준 보정 방향**: `close_f` 는 이음매 날 이후 전체를 1/ρ_adj 배 한다. 수익률(비율)만 쓰는 곳에는 영향이 없다. 수준을 쓰는 곳(모멘텀·`clean_dust` 의 1주 가격/AUM 문턱)은 이음매 뒤 가격이 실제 체결 가격과 다른 수준이 된다. `clean_dust` 문턱은 근사라 영향이 작다. 체결 비용은 비중(분수) 기반이라 수준 영향이 없다.
- **두 번째 원천**(PO-3.3): docstring(6~7행)에 따르면 `supply_demand` 종가는 정지 중 멈춰 있어 재개일 움직임을 이음매로 오판한다. 이 오판은 원천 1(`daily_bars_raw`)이 그 두 날 중 하나라도 비어 원천 2 로 넘어간 셀에서만 생긴다(48행, 원천 1 우선). 기본값 `None` 은 PO-2 동작이고, 6단계 러너는 `SECONDARY_MIN_ABS_RET = 0.3` 을 넘긴다(`riskmodel.py:25,31`). 0.3 문턱이면 KRX 가격제한폭(±30%) 안의 움직임은 원천 2 근거로는 이음매가 되지 않는다.
- **경계값**
  - `raw_sources` 가 비면 모든 셀이 판정 불가다. 이음매 0, `seam_cells_by_source` 빈 리스트.
  - `events` 가 비면 `explained` 는 모두 False 다(53행 `if len(events)`).
  - `src_id` 는 `int8` 이다. 원천 127 개까지 된다(지금 2 개).
  - `thr` 비교는 비율(`ρ_adj/ρ_raw`)이라 비대칭이다. ρ_adj 가 ρ_raw 의 1.2 배 초과 또는 0.8 배 미만이면 이음매 후보다. 로그 대칭(|log| > log 1.2)과 조금 다르다. 영향은 작다.
  - `close` 가 NaN 인 날은 `close_f` 도 NaN 이다. `jump` 는 이음매 셀 밖에서 0 이라 NaN 이 누적곱으로 퍼지지 않는다.
- **데이터 함정**: 원천 1 `daily_bars_raw.close` 는 2026-09-14 이후 애프터마켓 통합가다. 수정표 쪽도 같은 오염을 받는다면 비율 비교는 맞지만, 수정표만 정규장 기준이면 그 기간 전체가 큰 편차 후보가 된다. 지금 북 러너들은 END 가 그 이전이라(예: B 2023-12-28) 해당 없다. `read_seam_sources` 는 날짜 상한 가드(`CheckError`)를 걸지 않는다(대조 전용, `storage.py:504-507`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/seam.py:59-60,75` | 전날 종가가 NaN 인 셀(종가 공백 뒤 첫 날)은 ρ_adj 가 NaN 이라 판정에서 빠지고, 판정 불가 집계에도 잡히지 않는다. 북은 `Cff` 로 공백 전·후 종가를 바로 이으므로, 사건 기록 없이 공백을 건넌 수정표 이음매가 보유 수익에 들어갈 수 있다(확인 필요: 정지일이 패널에 NaN 으로 표현되는지와 실데이터 발생 수). | 공백 양끝(마지막 유효 종가 → 다음 종가)의 ρ_adj·ρ_raw 로 같은 판정을 하거나, 최소한 그런 셀 수를 `info` 에 보고한다. |
| 2 | Low | `src/swing_it/book/seam.py:55-58` | 사건은 `searchsorted` 로 찾은 셀 하나만 설명한다. 수정표 적용일이 사건 날짜와 하루 어긋나면 정상 수정이 이음매로 처리되어 그 날 수익이 0 이 된다(확인 필요: `corporate_actions.date` 의 의미). | 사건 앞뒤 ±1 거래일 창을 설명 범위로 두는 옵션을 두고, 창 변경 전후 `seam_cells` 를 비교 보고한다. |
| 3 | Info | `src/swing_it/book/seam.py:74` | `close_f` 는 이음매 뒤 수준을 1/ρ_adj 배 한다. 비율 계산에는 영향이 없지만 수준 사용처(1주 가격 문턱)에서는 실제 가격과 다르다. docstring(36행)이 "수준을 쓰는 모멘텀용"이라 밝힌다. | 현행 유지. |

## 7. 테스트 커버리지

- `tests/test_pead_optimizer_seam.py:19` `test_seam_dropped_split_kept_undeterminable_kept` — 이음매는 버리고, 사건 있는 분할은 남기고, 판정 불가는 남기는지.
- `:43` `test_fallback_source_is_not_mixed_across_days` — 원천을 날짜 사이에 섞지 않는지.
- `:52` `test_secondary_source_needs_impossible_move_po3` — 두 번째 원천 문턱.
- `tests/test_pead_optimizer_riskmodel.py` 와 `tests/real_db/test_b_json_reproduction.py:168` 이 `load_guarded` 경로로 간접 사용.
- 덮지 않는 것: 거래정지를 건넌 이음매, 사건 날짜 ±1 어긋남, `close_f` 수준 보정의 누적(이음매 2개 이상).
