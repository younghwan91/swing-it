# `src/swing_it/features/universe.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 135줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

종목군(유니버스) 정의를 담는다. 두 계열이 있다.

1. **`smallmid_universe`**(46~86줄, 롱 DataFrame): 시점 정합(PIT) 소형·중형주 적격 플래그다. 시총 순위 띠(`cap_rank`) 또는 절대 시총 띠
   (`cap_band`)에 ADV 하한을 더한다. 독스트링 26~28줄에 따르면 **호출자가 없다**. 유일한 소비자였던 `engine.panels.build_panels` 가
   미너비니 제거와 함께 삭제됐고, cap 기반 유니버스를 다시 세울 때를 위해 남겨 둔 것이다.
2. **시총 순위 띠 배열 함수**(89~135줄): 파이프라인 **1단계** 함수다(`src/swing_it/pipeline/stages.py:61`, `docs/PIPELINE.md:11`). PEAD 단계 B·
   전진 팔·ML 예측이 같은 정의를 쓴다(91~92줄). 적격 = 신호 유한 ∧ 20일 ADV ≥ 200억 ∧ U_t(위험모델 유니버스) 안에서 **시총 순위
   21~100위**다. 시총 순위는 유동성 필터 **뒤**의 순위다(core `staggered_tranche_backtest` 의 `cap_rank` 와 같다).

독스트링의 경고 두 가지:
- **순위 띠 함정**(6~14줄, 2026-07-12 발견): `cap_rank` 는 넘겨받은 유니버스 *안*에서 순위를 매긴다. 이미 유동성으로 걸러진 상위 500에서
  100~400위를 고르면 전 시장 시총 백분위 ~90(중앙값 ≈ 1조)이 된다. 소·중형주가 아니다.
- **생존편향 부분 해소**(21~24줄, 2026-11-02 측정): 시총 원천 `shares_outstanding_history` 에 폐지 전용 코드 440개 2,362행이 있지만
  듬성듬성하다(종목당 연 1점 안팎). 점 앞 구간의 종목-일은 시총이 없어 빠진다. ADV 만 쓰는 경로는 영향이 없다.

`docs/PIPELINE.md:33` 은 1단계 띠의 뜻을 보충한다. 시총 21~100위는 "as-of 주식수가 있는 종목 안의" 순위이고, 2021~22 측정에서 주식수 공백으로
평균 26.8종목이 순위에서 빠져 띠의 약 13% 가 전 시장 순위 띠와 달랐다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `CAP_RANK` | 상수 `tuple[int,int]` | `(100, 400)` — 101~400위 | — | 39 |
| `ADV_FLOOR` | 상수 `float` | `10000.0` (백만원 = 10억) | — | 40 |
| `CAP_BAND` | 상수 `tuple[float,float]` | `(3.0e11, 2.0e12)` 원 = 3천억~2조 | — | 43 |
| `smallmid_universe` | 함수 | `(cap_panel: DataFrame, adv_panel: DataFrame, *, cap_rank: tuple[int,int]\|None=CAP_RANK, cap_band: tuple[float,float]\|None=None, adv_floor: float=ADV_FLOOR) → DataFrame[code, date, eligible]` | `KeyError`(열 누락), `TypeError`(두 띠 모두 None) | 46 |
| `RANK_BAND` | 상수 `tuple[int,int]` | `(20, 100)` — 21~100위, 행 번호로 `order[20:100]` | — | 95 |
| `RANK_BAND_ADV_FLOOR` | 상수 `float` | `20000.0` (백만원 = 200억) | — | 97 |
| `m0_mask` | 함수 | `(t: int, sig: ndarray, adv: ndarray, in_u: ndarray, *, adv_floor: float=RANK_BAND_ADV_FLOOR) → ndarray[bool]` | `IndexError` | 100 |
| `rank_band_eligible` | 함수 | `(t: int, sig: ndarray, adv: ndarray, cap: ndarray, in_u: ndarray, *, adv_floor: float=…, cap_rank: tuple[int,int]=RANK_BAND) → ndarray[int]`(행 번호, 시총 내림차순) | `IndexError` | 105 |
| `u_exclusion` | 함수 | `(t, sig, adv, in_u, *, adv_floor=…) → float` | — | 114 |
| `u_exclusion_causes` | 함수 | `(t, sig, adv, cap, in_u, *, adv_floor=…) → dict[str, float]` | — | 121 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

**입력**
- `smallmid_universe`: 롱 `cap_panel(code, date, market_cap[원])`, 롱 `adv_panel(code, date, adv[백만원, 후행 20일 평균 거래대금])`.
  독스트링 16~18줄: 호출자가 as-of 시총(주식수 이력 × 가격)과 후행 ADV 를 넘기므로 분류가 미래를 보지 않는다.
- 배열 함수: 좌표 `(종목 N × 날짜 D)` 의 `sig`(신호), `adv`(20일 ADV, 백만원, core `_trailing_adv`), `cap`(시총, 원; as-of 주식수가 없으면 NaN),
  `in_u`(그날 위험모델 유니버스 U_t 소속, 길이 N bool), 날짜 번호 `t`.

**처리**
1. `smallmid_universe`(74~86줄): 두 패널의 `date` 를 문자열로 맞추고 `(code, date)` **inner** merge 를 한다. `cap_band` 가 있으면
   `lo ≤ cap < hi`, 없으면 날짜별 시총 내림차순 순위(`method="first"`, 동률은 행 순서)로 `lo < rank ≤ hi` 를 본다. `eligible = size_ok ∧ adv ≥ floor`.
2. `m0_mask`(100~102줄): `isfinite(sig[:,t]) ∧ adv[:,t] ≥ floor ∧ in_u`.
3. `rank_band_eligible`(105~111줄): `m0` 조건에 `isfinite(cap[:,t])` 를 더한 행들(`liq`)을 시총 내림차순 stable argsort 하고, `order[lo:hi]` 를 돌려준다.
4. `u_exclusion`(114~118줄): `base = 신호 유한 ∧ ADV ≥ floor` 중 `~in_u` 비율이다. `base` 가 0 이면 NaN 이다.
5. `u_exclusion_causes`(121~135줄): `base` 분모로 `cap_missing`(U 밖 ∧ 시총 없음), `risk_model`(U 밖 ∧ 시총 있음), `cap_missing_in_u`
   (U 안 ∧ 시총 없음)를 나눠 잰다. 앞 둘의 합이 `u_exclusion` 이다.

**출력**
- `smallmid_universe`: 롱 `code`·`date`(문자열)·`eligible`(bool). inner merge 라 어느 한쪽에 없는 종목-일은 **행이 없다**(False 가 아니다).
- `rank_band_eligible`: 정수 배열(행 번호). 순서는 시총 큰 순이다. 길이는 `min(hi, |liq|) − lo`(0 이상).
- `m0_mask`: 길이 N bool. `u_exclusion*`: 비율 float.
- 부수효과 없음.

```
(배열 경로, 파이프라인 1단계)
sig[:,t] finite ─┐
adv[:,t] ≥ 200억 ─┼─ AND ─> m0_mask(t)
in_u (U_t) ──────┘            │
                    + cap[:,t] finite
                              ▼
              argsort(−cap, stable) → order[20:100]  = rank_band_eligible(t)
                              │
              u_exclusion / u_exclusion_causes : (sig∧adv) 중 U_t·cap 결측 탈락 비율

(롱 경로, 휴면)
cap_panel ⋈ adv_panel (inner) → cap_band | per-date cap_rank → ∧ adv ≥ 10억 → eligible
```

## 4. 의존 관계

- import: `numpy`, `pandas`.
- 이 파일을 쓰는 곳(grep `features.universe`, 12건):
  - `src/swing_it/book/rank.py:9` — `rank_band_eligible`
  - `src/swing_it/book/parity.py:15` — `m0_mask`, `rank_band_eligible`
  - `src/swing_it/book/spec.py:7` — `RANK_BAND`, `RANK_BAND_ADV_FLOOR`
  - `src/swing_it/book/accounting.py:15` — `rank_band_eligible`, `u_exclusion`, `u_exclusion_causes`
  - `src/swing_it/validation/ic.py:16` — `RANK_BAND`, `RANK_BAND_ADV_FLOOR`, `rank_band_eligible`
  - `src/swing_it/pipeline/stages.py:61` — 1단계 등록(문자열)
  - `examples/pipeline_rank_book.py:27`
  - `research/experiments/pead_optimizer_b.py:61`, `research/experiments/pead_optimizer_c0.py:40`(167줄 독스트링 "구현은 features.universe 로 옮겼다")
  - `tests/test_universe.py:9`(`smallmid_universe`), `tests/test_book_units.py:27`

## 5. 함수별 심층 리뷰

### `smallmid_universe` (46~86줄)
- **PIT**: 함수 자체는 미래를 보지 않는다. 같은 날짜의 시총·ADV 만 쓴다. PIT 여부는 입력 패널이 as-of 로 만들어졌는지에 달려 있다.
- **두 띠 모두 None**: `cap_band=None, cap_rank=None` 이면 84줄 `cap_rank[0]` 에서 `TypeError` 다. 시그니처가 `cap_rank: … | None` 을 허용하므로
  명시적 오류 메시지가 낫다(발견 #3).
- **inner merge**(78줄): 시총이 없는 날(주식수 공백)은 결과에서 행 자체가 빠진다. 독스트링 21~24줄의 폐지 종목 공백이 여기서 "행 없음"이 된다.
- **순위 동률**: `rank(method="first")` 는 행 순서로 동률을 깬다. merge 결과 순서에 의존한다.
- 호출자가 없으므로(`tests/test_universe.py` 만) 실제 결과에 영향은 없다.

### `m0_mask` (100~102줄)
- `adv[:,t] >= adv_floor` 는 NaN 이면 False 다(경고 없음). 신호 NaN 도 제외된다.
- `in_u` 는 그날의 U_t 여야 한다. 함수는 `t` 로 `in_u` 를 자르지 않는다. 호출자가 날짜별 벡터를 넘긴다.

### `rank_band_eligible` (105~111줄)
- **동률·정렬**: `argsort(-cap, kind="stable")` 이므로 시총 동률은 행 번호 순이다. 테스트가 고정한다
  (`tests/test_book_units.py:38-48`, `(1,3)` 띠 → `[4, 0]`).
- **시총 결측 처리**: `isfinite(cap)` 을 적격 조건에 넣어 시총이 없는 종목은 순위 계산에서 빠진다. 그 종목이 실제로 대형주라면 뒤 종목이
  한 칸씩 올라와 띠가 위로 밀린다. `docs/PIPELINE.md:33` 이 정량화한 13% 차이다. 원인 분리는 `u_exclusion_causes` 의 `cap_missing_in_u` 가 한다.
- **띠보다 적은 종목**: `order[20:100]` 은 `|liq| ≤ 20` 이면 빈 배열이다. 예외가 아니다. 하류가 빈 적격을 처리해야 한다.
- **시점**: `adv[:,t]` 가 `t` 종가까지의 후행 20일 평균이면(core `_trailing_adv`) PIT 다. 시총도 `t` 시점 as-of 주식수 × `t` 종가여야 한다.
  이 함수는 검사하지 않는다.
- **2026-09-14 이후**: `cap` 이 종가 기반이면 애프터마켓 오염 종가가 순위에 들어간다. 파이프라인 경로는 core `load_risk_inputs` 가
  `end ≥ 2026-09-14` 를 거부한다고 `docs/PIPELINE.md:47` 이 적으므로 지금 경로로는 그 구간에 닿지 않는다.

### 유니버스 정의 정책 검토 — 거래대금 대 시총 순위
- 이 리뷰의 점검 항목인 "유니버스는 거래대금으로 정하고 시총 순위로 자르지 않는다"는 사용자가 2026-10-13 에 내린 지시다(프로젝트 메모
  `feedback-universe-trade-value-not-cap`: "종목군을 시가총액 상위 N 으로 제한하지 않는다. 그날 또는 그 즈음 거래대금이 충분하면 매매 대상이다").
- 1단계 표준 함수 `rank_band_eligible` 은 ADV 하한(거래대금) **뒤에 시총 21~100위로 자른다**. 즉 시총 상위 100 에서 상위 20 을 뺀 띠다.
  지시와 정면으로 다르다. 이 정의는 PEAD 사전등록(PREREG §2) 값이고 단계 B·전진 팔 재현에 묶여 있다(91~92줄). 사전등록 값을 바꾸는 것은
  새 가설이라는 연구 규율상, 기존 재현 경로를 고치는 것이 답은 아니다.
- 문제는 **새 연구의 기본값**이다. `pipeline/stages.py:61` 이 1단계 함수로 이것 하나만 등록하고, `RANK_BAND`·`RANK_BAND_ADV_FLOOR` 가
  `book/spec.py:7`·`validation/ic.py:16` 의 기본 인자다. 파이프라인을 따라가는 새 연구(스윙 포함)는 아무 선택 없이 시총 띠 유니버스를 받는다.
  거래대금만으로 정의하는 1단계 함수는 이 모듈에 없다(발견 #1).
- 같은 파일의 휴면 `smallmid_universe` 도 기본이 시총 순위 띠(`CAP_RANK`)다.

### `u_exclusion` (114~118줄), `u_exclusion_causes` (121~135줄)
- 분모 `base` 는 U_t·시총 조건 전의 집합이다. 분모 0 → NaN.
- `cap_missing + risk_model == u_exclusion` 항등식은 테스트가 고정한다(`tests/test_book_units.py:50-61`).
- `cap_missing_in_u` 는 `u_exclusion` 에 들어가지 않는 별도 지표다(U 안이지만 순위에서 빠짐).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/features/universe.py:94-111` | 파이프라인 1단계 표준 유니버스가 ADV 뒤 **시총 21~100위**다. 사용자 지시(2026-10-13, "시총 상위로 자르지 않고 거래대금만 충분하면 대상")와 다르다. 사전등록·재현 경로에는 맞지만, 거래대금만 쓰는 1단계 대안이 없어 새 연구가 기본으로 시총 띠를 받는다(`src/swing_it/pipeline/stages.py:61`, `src/swing_it/book/spec.py:7`, `src/swing_it/validation/ic.py:16` 기본 인자). | 재현용 `rank_band_eligible` 은 그대로 두고, 거래대금(그날·최근 며칠 ADV, 자본 대비 용량)만으로 정하는 1단계 함수를 추가해 새 연구 기본으로 등록한다. 독스트링에 "PEAD 재현 전용"을 적는다. |
| 2 | Info | `src/swing_it/features/universe.py:108-110` | 시총 결측 종목이 순위에서 빠져 띠가 위로 밀린다(`docs/PIPELINE.md:33`: 띠의 약 13% 가 전 시장 띠와 다름). 문서화·계측(`cap_missing_in_u`)돼 있다. | 주식수 백필(quant-airflow 요청) 전까지 결과 보고에 `cap_missing_in_u` 를 함께 싣는다. |
| 3 | Low | `src/swing_it/features/universe.py:50-51, 84` | `cap_rank=None, cap_band=None` 이면 `cap_rank[0]` 에서 `TypeError`. 시그니처는 None 을 허용한다. | 둘 다 None 이면 `ValueError("cap_rank 또는 cap_band 하나는 필요")`. 호출자가 없으니 삭제도 고려한다. |
| 4 | Info | `src/swing_it/features/universe.py:78` | `smallmid_universe` 는 inner merge 라 시총·ADV 중 하나가 없는 종목-일이 False 가 아니라 행이 없다. 휴면 함수라 영향 없음. | 되살릴 때 outer merge + False 로 바꾼다. |

## 7. 테스트 커버리지

- `tests/test_universe.py`(`smallmid_universe` 전용): 띠가 대형·초소형을 빼고 중간을 남김, 상수가 사전등록값(`CAP_RANK`, `ADV_FLOOR`),
  `cap_band` 가 순위 함정에 면역, `cap_band` 우선, 날짜별 순위.
- `tests/test_book_units.py`:
  - `test_rank_band_is_cap_order_inside_the_liquid_signal_universe`(38줄): NaN 신호·ADV 미달 제외 뒤 순위, 띠 슬라이스, U_t 제외, `m0_mask`, `u_exclusion`.
  - `test_u_exclusion_causes_split_missing_cap_from_a_risk_model_drop`(50줄): 세 원인 분리, 합 항등식, 분모 0 → NaN.
  - `test_simulate_records_the_u_exclusion_causes_without_touching_u_excl`(63줄): 북 시뮬레이터가 원인을 기록.
- 간접: `tests/test_ic_validation.py`(`validation.ic` 를 통해 `rank_band_eligible` 사용), `tests/test_pead_optimizer_book_golden.py`(골든 재현).

덮지 않는 경로:
- 시총 결측 종목이 띠를 밀어 올리는 효과(`cap` NaN 이 대형주인 경우)의 명시 테스트.
- 적격 종목 수가 `lo` 이하일 때 빈 배열.
- `smallmid_universe` 의 두 띠 None 경로.
