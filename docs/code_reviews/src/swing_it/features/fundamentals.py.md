# `src/swing_it/features/fundamentals.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 304줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

DART 분기 실적에서 실적 피처를 만드는 모듈이다. 핵심은 `earnings_yoy_panel` 이다. 종목·거래일마다 **그날까지 공개된 최신 YoY**를
붙이는 backward as-of 조인이고, 정정공시가 있으면 이중 시간축(bitemporal)으로 버전을 고른다. 그 위에 E/P 가치 팩터
(`earnings_yield_panel`), 횡단면 순위 혼합(`blend_rank`), PEAD⊕가치 결합 레시피(`combined_signal`)를 얹는다.

모듈 독스트링(1~17줄)은 이 모듈을 "이 프로젝트에서 검증된 유일한 알파"인 PEAD 신호의 원천으로 소개한다. 정확성의 핵심 성질을
**no look-ahead** 로 정의하고, 그 근거를 "분기 YoY 는 `avail_date`(공시 공개일 = 분기말 + 제출 시차) 이후에만 쓴다"로 든다(7~12줄).

**주의**: 레포 `CLAUDE.md` 와 `earnings_asof.py` 독스트링(3~7줄)은 `avail_date` 가 제출 마감일 고정값이라 정기보고서의 18% 가 그보다 늦게
접수되고, `avail_date` 만 보는 경로(`earnings_yoy_panel` 기본 사용)는 as-of 규칙을 어긴다고 적는다. 이 모듈 독스트링의 "no look-ahead"
주장은 **입력 `avail_col` 이 진짜 공개일일 때만** 참이다. 실적 as-of 정문은 지금 `earnings_asof.load_yoy_strict` 이고, 이 모듈의
`earnings_yoy_panel` 은 그 내부 엔진으로 쓰인다(`earnings_asof.py:89-90`).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `QUARTER_LAG_DAYS` | 상수 `int` | `45` | — | 26 |
| `ANNUAL_LAG_DAYS` | 상수 `int` | `90` | — | 27 |
| `available_date` | 함수 | `(period_end: pd.Timestamp \| str, *, is_annual: bool) → pd.Timestamp` | 날짜 파싱 오류 | 30 |
| `earnings_yoy_panel` | 함수 | `(earnings: DataFrame, trading_dates: list[str], *, avail_col: str="avail_date", value_col: str="yoy", knowledge_col: str\|None=None, key_cols: tuple[str,...]=("code","period"), tie_col: str\|None=None) → DataFrame[code, date, yoy, age_days]` | `KeyError`(열 누락), 날짜 형식 오류 시 `ValueError` | 62 |
| `earnings_yield_panel` | 함수 | `(annual_earnings: DataFrame, market_cap: DataFrame, *, avail_col: str="avail_date", earnings_col: str="netinc") → DataFrame[code, date, ep]` | 같음 | 190 |
| `blend_rank` | 함수 | `(panels: list[DataFrame], weights: list[float], *, value_cols: list[str]) → DataFrame[code, date, signal]` | `AssertionError`(빈 `panels`) | 231 |
| `combined_signal` | 함수 | `(earnings: DataFrame, market_cap: DataFrame, trading_dates: list[str], *, value_weight: float=0.25) → DataFrame[code, date, signal]` | 위 함수들의 예외 | 262 |

비공개(사실상 공개):
- `_asof_yoy(ea, dates, value_col)` (45줄) — 종목별 `merge_asof(direction="backward")` 루프. `(code, date, yoy, age_days)` 롱 프레임.
- `_yoy_vec(cur, prior)` (296줄) — `(cur − prior)/|prior|`, prior 0·NaN 이면 NaN. 독스트링(299~301줄)이 "이름만 비공개, 연구 게이트들이
  import 하므로 표면의 일부"라고 명시한다. 실제 import: `earnings_asof.py:27`, `research/experiments/pead_refinement.py:45`,
  `regime_switch.py:27`, `prop_feasibility.py:46`, `pead_optimizer_c0.py:128`.

## 3. 데이터 흐름

**입력**
- `earnings`(롱): 최소 `code`, `avail_col`, `value_col`. bitemporal 이면 `key_cols`(`code`,`period`)와 `knowledge_col` 도 있어야 한다.
  날짜 열은 `YYYYMMDD` 또는 `YYYY-MM-DD` 문자열(또는 문자열화했을 때 그 꼴이 되는 값)이다(126, 135~136줄). 원천은 DB `earnings` 표
  (`code, period, avail_date, knowledge_date, netinc, netinc_prior, …`, PK `(code, period, knowledge_date)`)이고, `storage.read_earnings` 로 읽는다.
  모듈 독스트링 16줄이 가리키는 `swing_it.collectors.dart_earnings` 는 **이 커밋에 없다**(`src/swing_it/` 에 `collectors/` 디렉터리 없음).
- `trading_dates`: `YYYY-MM-DD` 문자열 목록. 내부에서 정렬한다(112줄).
- `market_cap`(롱): `code`, `date`, `market_cap`(원). 호출자 `strategies/pead.py` 는 `market_cap_panel(prices, shares)` 로 만든다.

**처리**
1. `earnings_yoy_panel` 공통부(112~127줄): 날짜를 datetime Series 로 만들고, 필요한 열만 복사해 `_avail` 을 파싱한다. `_avail`·`value_col`
   결측 행을 버린다. `by_avail` 정렬을 한다. `tie_col` 이 없으면 `_avail` 만으로 정렬하는데, pandas 기본 quicksort 는 **불안정**하다.
   `tie_col` 이 있으면 `[_avail, tie_col]` stable 정렬이다(120~123줄).
2. **단일 시간축 경로**(129~133줄, `knowledge_col=None`): `_asof_yoy` 로 종목별 backward as-of 를 한다. 날짜 d 에 `_avail <= d` 인
   마지막 행의 값이 붙는다. 같은 `_avail` 동률이면 정렬상 마지막 행이 이긴다.
3. **이중 시간축 경로**(135~187줄):
   - `_know` 를 파싱하고 결측을 버린다(135~137줄). `_valid_from = max(_avail, _know)`(139줄).
   - 키별 버전 수를 센다(142줄). **평범한 행** = 버전 1개 ∧ `_know <= _avail`(145줄). 평범한 행만 있으면 단일 경로와 같다(148~152줄).
   - 비평범 행의 `_valid_from` 들을 사건 시각으로 삼아 타임라인을 구간으로 나눈다(146, 154줄). 경계는 `dates.min()` 과 `(min, max]` 안의 사건이다.
   - 구간마다(156~181줄): 비평범 행 중 `_know <= 구간 첫 거래일` 인 것만 남기고, 키별 최신 `_know` 하나만 둔다(166~169줄).
     평범한 행 전체와 합쳐(170줄) 그 구간 날짜에 대해 `_asof_yoy` 를 돈다. 날짜별 공시 게이팅은 `merge_asof` 의 `_avail` 이 맡는다.
   - 아직 아무것도 모르는 구간은 전 종목 NaN 행을 채운다(172~180줄). 단일 경로가 첫 공시 이전 날짜에도 NaN 행을 남기므로 모양을 맞추는 것이다.
4. `_asof_yoy`(45~59줄): 종목마다 `merge_asof(left=dates, right=g[_avail, yoy], direction="backward")` 를 하고,
   `age_days = (date − _avail).days` 를 붙인다.
5. `earnings_yield_panel`(219~228줄): `market_cap` 날짜 집합으로 `earnings_yoy_panel(value_col=earnings_col)` 을 돌려 최신 연간 순이익을 붙인다.
   시총과 `(code,date)` inner merge 를 하고 `ep = netinc / market_cap`(시총 ≤0 이면 NaN)을 계산한다.
6. `blend_rank`(247~259줄): 패널마다 날짜별 백분위 순위 `_r{i}` 를 매기고, `(code, date)` outer merge 뒤
   `signal = Σ w_i · _r{i}`(`sum(min_count=1)`)을 계산한다.
7. `combined_signal`(290~293줄): YoY 패널(`avail_date` 단일 경로), `period` 가 `Q4` 로 끝나는 행만 쓴 E/P, `[1−w, w]` 순위 혼합이다.

**출력**
- `earnings_yoy_panel`: 롱 `code`·`date`(`YYYY-MM-DD` 문자열)·`yoy`(float)·`age_days`(float, 공시 후 달력일). 첫 공시 전은 NaN 이다.
  행 수는 (등장 종목 수 × 날짜 수)다(실적이 있는 종목만, 없는 종목은 행이 없다).
- `earnings_yield_panel`: 롱 `code`·`date`·`ep`.
- `blend_rank`, `combined_signal`: 롱 `code`·`date`·`signal`(0~1 가중 순위 합).
- 부수효과 없음(순수 함수).

```
earnings (code, period, avail, [knowledge], value)
   │ parse _avail, dropna, sort(_avail[, tie_col])
   ├─ knowledge_col 없음 ─────────────> _asof_yoy (code별 merge_asof backward)
   └─ knowledge_col 있음
        _valid_from = max(_avail,_know); plain = 단일버전 ∧ _know ≤ _avail
        사건 = 비평범 행 _valid_from → 구간 분할
        구간마다: 평범 행 전체 + (비평범 ∧ _know ≤ 구간시작, 키별 최신) → _asof_yoy
   ▼
(code, date, yoy, age_days)
   │                                market_cap (code,date,원)
   │  Q4 행 → earnings_yoy_panel(netinc) ─┤ inner merge → ep = netinc/cap
   ▼                                       ▼
blend_rank([yoy, ep], [1−w, w]) : 날짜별 pct rank → 가중합(min_count=1)
   ▼
signal (code, date)  ──> strategies.pead.staggered_backtest 등
```

## 4. 의존 관계

- import: `numpy`, `pandas`. 내부 의존 없음(순수).
- 이 파일을 쓰는 곳(grep `features.fundamentals`, 29건. 코드 import 대표):
  - `src/swing_it/features/earnings_asof.py:27` — `_yoy_vec`, `earnings_yoy_panel`(as-of 정문의 엔진)
  - `src/swing_it/strategies/pead.py:277` — `combined_signal`, `earnings_yoy_panel`(CLI `sw-pead` `main`, 316줄)
  - `research/experiments/pead_refinement.py:45`, `regime_switch.py:27`, `prop_feasibility.py:46`, `pead_optimizer_c0.py:128` — `_yoy_vec`, `earnings_yoy_panel`
  - `research/experiments/ml_forecast_data.py:131` — 모듈 전체
  - 테스트: `tests/test_fundamentals.py:8`, `tests/test_earnings_bitemporal.py:15`, `tests/test_parity_pead.py:24`, `tests/test_pead.py`(33~177줄 12건), `tests/test_ml_forecast_features.py:232`
  - 문서 참조: `src/swing_it/storage.py:398`, `src/swing_it/engine/panels.py:73`, `src/swing_it/strategies/pead.py:4, 67`

## 5. 함수별 심층 리뷰

### `available_date` (30~42줄)
분기말 + 45일(분기·반기), + 90일(연간)이다. 한국 법정 제출 기한과 같다. 이 커밋에서 테스트 외 호출자는 없다(grep `available_date(` →
`tests/test_fundamentals.py:18-19` 만). 마감일 고정값이라는 점에서 DB `avail_date` 와 같은 성질이다. 실제 접수가 마감보다 늦으면 미래 정보가 된다.
이 함수를 백테스트 공개일로 쓰면 `earnings_asof` 가 고친 문제를 다시 들여온다(발견 #5).

### `_asof_yoy` (45~59줄)
- `merge_asof` 는 right 가 `_avail` 로 정렬돼 있어야 한다. 호출 전 `by_avail` 이 보장한다(127, 181줄). `groupby(sort=False)` 의 그룹 안 순서는
  원래 순서를 유지하므로 정렬이 깨지지 않는다.
- 같은 `_avail` 에 여러 행이 있으면 `merge_asof` 는 마지막 행을 고른다. `tie_col=None` 이면 그 "마지막"이 불안정 정렬의 결과라 입력 순서에
  따라 바뀐다. 독스트링(95~97줄)이 이를 밝히고, 패리티 때문에 기본값을 유지한다고 적는다.
- 종목 수만큼 파이썬 루프를 돈다. 2,500 종목 × 2,500 날짜면 600만 행이다. bitemporal 경로에서는 이를 구간 수만큼 반복한다(성능).
- `age_days` 는 그 값의 `_avail` 기준이다. bitemporal 에서 정정 시점이 아니라 원 공시 시점 기준이다(테스트
  `test_age_days_measures_filing_age_not_restatement_age` 가 고정).

### `earnings_yoy_panel` (62~187줄)

**as-of 정확성(단일 경로).** `_avail <= date` backward 조인은 공개일 **당일**부터 값을 쓴다. 공개일 당일 종가 신호로 다음 날 진입하는
엔진 규약이면 당일 장후 공시도 안전하다. 그러나 `avail_col` 이 DB `avail_date`(제출 마감일)이면, 마감 뒤에 접수된 18% 는 접수 전에 쓰인다
(`CLAUDE.md`). **이 함수 자체는 입력 날짜를 믿는다.** 진짜 공개일 규칙은 `earnings_asof.yoy_strict_wide` 가 `known_date` 를 만들어 넘기는 방식으로
적용된다. 모듈 독스트링 7~12줄의 "a figure is never used before it was public"은 `avail_date` 를 진짜 공개일로 오해하게 만든다(발견 #2).

**bitemporal 경로의 정확성.**
- 구간 시작 시점 스냅샷: 비평범 행은 `_know <= seg.iloc[0]`(구간 첫 거래일)으로 거른다. 구간 경계가 모든 비평범 행의 `_valid_from` 이므로
  구간 안에서 새로 알려지는 비평범 버전은 없다. 따라서 구간 내 모든 날에 대해 스냅샷이 정확하다.
- 경계 사건이 거래일이 아니면(주말 접수) `seg = dates >= lo` 의 첫 거래일이 구간 시작이 된다. 그 첫 거래일 ≥ 사건 시각이므로 해당 버전이 포함된다.
- 평범한 행을 구간 시작으로 거르지 않는 이유(161~165줄 주석): 거르면 구간 *안에서* 공시되는 최신 분기가 잘린다. 대신 `merge_asof` 의
  `_avail` 게이팅에 맡긴다. 평범한 행은 `_know <= _avail` 이므로 `_avail` 게이팅이 knowledge 게이팅을 포함한다. 올바르다.
- 비평범 행이 구간에 포함되면 그 행의 `_avail` 은 `merge_asof` 가 다시 게이팅한다. 늦게 수집된 행(`_know > _avail`, 단일 버전)은
  `_valid_from = _know` 구간부터 포함된다. 수집 전 사용이 막힌다(테스트 `test_late_collected_filing_is_not_usable_before_collection`).
- 경계 `bounds` 는 `dates.min() < e <= dates.max()` 인 사건만이다. `dates.min()` 이전 사건은 첫 구간 스냅샷에 이미 반영된다
  (`_know <= seg.iloc[0]`). 올바르다.
- `_know` 결측 행은 137줄에서 **조용히 버린다**. DB 스키마상 `knowledge_date` 는 NOT NULL 이라 정상 경로에서는 영향이 없다.

**경계값**
- 빈 `earnings`: 단일 경로는 `_asof_yoy` 가 빈 프레임(열 4개)을 돌려준다. bitemporal 경로도 `events` 가 비어 같은 결과다.
- 빈 `trading_dates`: `dates.min()` 이 NaT 다. bitemporal 경로의 154줄 비교에서 사건이 하나도 안 들어가고, `seg` 가 비어 `frames` 가 빈 채로
  빈 프레임을 돌려준다고 본다(실행 확인 안 함).
- `value_col` 결측 행은 127줄에서 버려진다. 새 분기의 값이 NaN 이면 직전 분기 값이 계속 쓰인다(`earnings_asof` 리뷰 발견 #3 과 같은 성질).

### `earnings_yield_panel` (190~228줄)
- 분자: 최신 "연간" 순이익. 무엇이 연간인지는 호출자가 정한다. `combined_signal` 은 `period` 가 `Q4` 로 끝나는 행을 연간으로 본다(291줄).
  DB `earnings` 표의 `Q4` 행 `netinc` 가 **연간 누적인지 4분기 단독인지는 이 코드에서 확인되지 않는다**(스키마 주석은 `'2020Q1'` 꼴이라고만
  적는다). 4분기 단독이면 E/P 가 "연간 이익/시총"이 아니라 "4분기 이익/시총"이다. 순위만 쓰므로 단조 변환은 무해하지만, 4분기 계절성
  (일회성 비용 인식)이 섞여 의미가 달라진다(발견 #4, 확인 필요).
- 분자의 as-of 도 `avail_date` 단일 경로다(220~222줄). 위 18% 문제를 그대로 안는다.
- 분모: 그날 시총이다. `CLAUDE.md` 대로 원 종가 × 그 시점 주식수(`shares_outstanding_history` knowledge_date as-of)여야 한다. 이 함수는
  넘겨받은 값을 믿는다.
- `inner` merge 라 시총이 없는 날(주식수 공백)은 행이 사라진다. 결측이 "행 없음"이 되는데, `blend_rank` 의 outer merge 에서 E/P 다리가
  빠진 행으로 남는다(아래).

### `blend_rank` (231~259줄)
- 패널마다 **자기 행 집합 안에서** 날짜별 백분위 순위를 매긴다(251줄). 두 패널의 종목 집합이 다르면 같은 순위 0.5 가 다른 모집단의 중앙을 뜻한다.
- **결측 다리의 처리(발견 #3).** outer merge 뒤 `(merged[rank_cols] * w).sum(axis=1, min_count=1)`(258줄)은 결측 순위를 0 으로 친다. E/P 가 없는
  종목(시총 결측·연간 실적 없음)의 신호는 `0.75 × yoy순위` 로 상한이 0.75 다. 즉 **최하위 E/P 와 같은 취급**을 받는다. 가중치 재정규화
  (`Σ w_i r_i / Σ w_i`, 있는 다리만)가 아니다. 신규 상장·주식수 공백 종목이 체계적으로 깎인다. 주식수 공백은 폐지 종목에 많다
  (`universe.py:21-24` "폐지 전용 코드 440개 … 듬성듬성")는 점에서 생존 집단과 비생존 집단을 다르게 다루는 편향이 될 수 있다. 독스트링은 이
  동작을 적지 않는다("over the union of (code, date) present in any panel", 244~245줄).
- `weights` 길이와 `panels` 길이가 다르면 `zip` 이 짧은 쪽에 맞추고, 257줄 `pd.Series(weights, index=rank_cols)` 가 길이 불일치로
  `ValueError` 를 낸다. `value_cols` 가 짧으면 일부 패널이 조용히 무시된다(`zip(panels, value_cols)`, 248줄).
- 빈 `panels` → `assert merged is not None`(255줄)에서 `AssertionError` 다.

### `combined_signal` (262~293줄)
- 독스트링(269~276줄)은 이 함수를 "The validated tradeable signal"이라 부르고 "IR ≈ 1.0, 4/4 regime buckets positive"를 적는다.
- **as-of 위반(발견 #1).** 290줄 `earnings_yoy_panel(earnings.dropna(subset=["yoy"]), trading_dates)` 는 `avail_date` 만 쓴다. 정기보고서 접수일
  규칙도, 정정 버전 선택(`knowledge_col`)도 없다. `earnings_asof.py:7` 이 "이 규칙을 어긴다"고 지목한 바로 그 경로다. 입력이 버전이 여럿인
  DB 원본이면 같은 `(code, period)` 의 여러 버전이 모두 as-of 후보가 되어, 최신 정정본이 원 공시일에 보이는 룩어헤드가 생긴다
  (`storage.read_earnings` 독스트링 "접어서 쓰면 … 조용한 룩어헤드"). 호출자 `strategies/pead.py` `main` 은 CSV 를 읽는데, CSV 생성 방식이
  이 코드에서 보장되지 않는다.
- 이 함수의 유일한 비테스트 호출자는 CLI `sw-pead`(`strategies/pead.py:316`)다. 연구 러너는 쓰지 않는다. 그러나 "validated"라는 이름 때문에
  새 사용자가 정문으로 오인할 위험이 크다.
- `trading_dates` 와 `market_cap` 날짜 집합이 다르면 YoY 와 E/P 의 날짜 축이 다르다. outer merge 가 그 차이를 결측 다리(위 0 처리)로 만든다.

### `_yoy_vec` (296~304줄)
- `prior` 가 0 또는 NaN 이면 NaN 이다. 음수 prior 는 절댓값으로 나눠 적자 축소를 양의 성장으로 읽는다(관행).
- `cur` NaN 이면 NaN 이다. 분모가 매우 작으면(|prior| ≈ 0) YoY 가 폭발한다. 순위 신호에서는 상위 꼬리로 몰린다. 윈저·클립은 없다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | High | `src/swing_it/features/fundamentals.py:290-292` | `combined_signal`("validated tradeable signal")이 `avail_date` 단일 시간축 경로를 쓴다. 정기보고서 접수일 규칙(18% 지연)도, 정정 버전 선택도 없어 `CLAUDE.md`·`earnings_asof.py:7` 이 금지한 룩어헤드 경로다. 호출자: `src/swing_it/strategies/pead.py:316` (CLI). | YoY 다리를 `earnings_asof.yoy_strict_wide`(또는 `known_date`·`knowledge_col` 을 받는 인자)로 바꾸거나, 함수에 "재현 전용·as-of 미보장" 경고를 달고 독스트링의 "validated"를 내린다. 가드레일 린트에 `combined_signal` 사용 금지를 추가하는 것도 방법이다. |
| 2 | Medium | `src/swing_it/features/fundamentals.py:7-12, 72-76` | 모듈·함수 독스트링이 `avail_date` 를 "공개일"로 정의하고 "never used before it was public"을 보증한다. 실제 `avail_date` 는 제출 마감일이라 18% 가 늦다. 독자가 기본 인자로 쓰면 룩어헤드다. | 독스트링에 "`avail_col` 은 진짜 공개일이어야 한다. DB `avail_date` 는 아니다. 정문은 `earnings_asof.load_yoy_strict`"를 적는다. |
| 3 | Medium | `src/swing_it/features/fundamentals.py:253, 258` | `blend_rank` 가 outer merge 후 결측 다리를 0(최하위)으로 합산한다(`sum(min_count=1)`). E/P 없는 종목(시총·연간실적 결측, 주식수 공백이 많은 폐지 종목 포함)의 신호 상한이 `1−w` 로 깎인다. 독스트링에 없다. | 있는 다리만으로 가중치를 재정규화하거나(`Σw·r / Σw[notna]`), 결측 처리 방침을 인자로 받고 독스트링에 적는다. 패리티 고정이 걸려 있으면(`tests/test_parity_pead.py`) 새 인자로 분리한다. |
| 4 | Low | `src/swing_it/features/fundamentals.py:291` | `period` 가 `Q4` 인 행의 `netinc` 를 "연간 순이익"으로 쓴다. DB 의 Q4 `netinc` 가 연간 누적인지 4분기 단독인지 코드에서 확인되지 않는다(확인 필요). | 수집 쪽(quant-airflow) 정의를 확인해 독스트링에 적는다. 단독이면 E/P 를 TTM 합으로 만든다. |
| 5 | Low | `src/swing_it/features/fundamentals.py:16, 24-42` | 독스트링이 존재하지 않는 `swing_it.collectors.dart_earnings` 를 가리킨다. `available_date` 는 마감일 기반 공개일 근사라 백테스트에 쓰면 18% 지연 룩어헤드를 다시 들여온다. 테스트 외 호출자는 없다. | 참조를 `storage.read_earnings`·`earnings_asof` 로 고친다. `available_date` 에 "마감일 근사, 백테스트 공개일로 쓰지 말 것"을 적거나 삭제한다. |
| 6 | Info | `src/swing_it/features/fundamentals.py:120-122` | `tie_col=None`(기본)의 동률 승자가 불안정 정렬에 달려 있다. 독스트링이 밝힌 패리티 사유로 유지 중이다. | 새 호출자는 `tie_col="period"` 를 쓴다(이미 `earnings_asof` 가 그렇게 한다). |
| 7 | Info | `src/swing_it/features/fundamentals.py:156-181` | bitemporal 경로가 정정 사건마다 전 종목 `_asof_yoy` 를 다시 돈다(사건 수 × 종목 수 파이썬 루프). | 정확성 문제는 아니다. 느려지면 사건이 걸린 종목만 다시 계산하도록 좁힌다. |

## 7. 테스트 커버리지

- `tests/test_fundamentals.py`(88줄): `available_date` 시차, 공개일 전 미사용, 최신 공시 승리·`age_days`, `YYYYMMDD`·`YYYY-MM-DD` 정규화,
  E/P 룩어헤드 안전성·값, `blend_rank` 혼합, `combined_signal` 배선.
- `tests/test_earnings_bitemporal.py`(148줄): 정정 전 비가시, `knowledge_col` 생략 시 기존 동작 동일, 새 분기가 옛 분기 정정보다 우선,
  늦게 수집된 공시 차단, `age_days` 는 원 공시 기준, 종목 독립, 3버전 선택, 정정이 다른 분기를 건드리지 않음, 최신 분기 정정이 knowledge 날에 뒤집힘.
- `tests/test_pead.py`(12건), `tests/test_parity_pead.py`: PEAD 백테스트 경로에서 `earnings_yoy_panel`·`blend_rank` 패리티.
- `tests/test_book_units.py`: `earnings_asof` 를 통한 간접 검사(`tie_col="period"`, `known_date` 경로).

덮지 않는 경로:
- `blend_rank` 에서 한 다리가 결측인 행의 점수(발견 #3). 테스트는 두 다리가 모두 있는 경우만 본다.
- `combined_signal` 에 다중 버전 입력을 넣었을 때의 룩어헤드(발견 #1).
- `weights`·`value_cols` 길이 불일치, 빈 `trading_dates`.
