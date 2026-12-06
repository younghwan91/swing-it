# `src/swing_it/features/catalysts.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 114줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

DART 공시 접수 목록을 "호재 사건" 표로 바꾸는 모듈이다. 스윙 1호 가설(공시 촉매 × 수급 확인 × 추세,
`research/logs/catalyst_flow_swing/VERDICT.md`)의 뉴스 축이다. 커밋 33d05e7(2026-10-08)에서 `flows.py`·`technical.py` 와 함께 들어왔다.

모듈 독스트링이 밝힌 설계 이유:

- **원천 선택(3~6줄).** DB 의 뉴스 이력(`news_articles`·`news_judgments`)은 2026-09 부터 한 달뿐이다. 반면 scalp-it 이 모은 DART 접수
  목록은 2016-09 부터 10년치가 있고, 보고서 이름이 사건 종류를 알려 준다. "시점 안전하게 얻는 유일한 장기 원천"이다.
- **분류 기준(8~10줄).** scalp-it 의 `material_type` 은 범주가 넓다(자기주식 *처분*, 가족친화인증, 유형자산 *양도* 가 섞인다,
  2026-10-08 실측). 그래서 `report_nm` 패턴으로 호재 방향이 분명한 보고서만 고른다.
- **시점 규약(12~14줄).** 원천에는 접수일만 있고 시각이 없다. 사건일은 "접수일 이후 첫 거래일"이고, 그날 종가까지의 정보로
  판단해 **다음 거래일 시가**에 산다. 장중 공시에는 늦고 장후 공시에는 제때다. 엣지를 낮게 잡는 쪽으로 보수적이다.
- 순수 함수에 sqlite 리더 하나를 더한 구성이다. kr_quant DB 는 건드리지 않는다(16줄).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `DEFAULT_DART_DBS` | 상수 `tuple[str, ...]` | `~/git/scalp-it/data/{dart_full.db, dart_2024.db, dart.db}` | — | 28 |
| `CATALYST_RULES` | 상수 `dict[str, tuple[tuple[str,...], tuple[str,...]]]` | 가족 → (포함 패턴, 제외 패턴). `supply_contract`·`buyback`·`capex`. "사전등록 2026-10-08 — 바꾸면 새 가설" | — | 34 |
| `dart_db_paths` | 함수 | `() → list[str]` | — | 43 |
| `read_dart` | 함수 | `(paths: list[str] \| None = None, *, start: str \| None = None, end: str \| None = None) → pd.DataFrame` | sqlite 오류(테이블·열 없음) | 48 |
| `classify_catalyst` | 함수 | `(report_nm: str \| None) → str \| None` | — | 77 |
| `catalyst_events` | 함수 | `(dart: pd.DataFrame) → pd.DataFrame` | `KeyError`(열 누락) | 87 |
| `align_to_trading_days` | 함수 | `(events: pd.DataFrame, trading_days: pd.DatetimeIndex) → pd.DataFrame` | — | 98 |

비공개:
- `_CORRECTION_PREFIX = "[기재정정]"` (40줄) — `classify_catalyst` 가 정정 공시를 거르는 접두.

## 3. 데이터 흐름

**입력**
- scalp-it DART 사본 sqlite 파일들(`DEFAULT_DART_DBS` 또는 환경변수 `SWING_DART_DBS`, `os.pathsep` 구분). 표 `disclosures` 의
  `rcept_no`(접수번호, PK), `rcept_dt`(`YYYYMMDD` 문자열), `code`, `report_nm`, `material_type`, `is_correction`(0/1, scalp-it
  `scalp_it/dart/classify.py:67` 의 `is_correction(report_nm)` 판정값)을 읽는다. 읽기 전용 URI(`mode=ro`)로 연다(59줄).
- `align_to_trading_days` 의 `trading_days`: 호출자가 넘기는 거래일 `DatetimeIndex`. 실제 호출자는 가격 패널 인덱스
  (`research/signals/catalyst_flow.py:92` 의 `p.days` = `close.index`)를 넘긴다.

**처리**
1. `read_dart` (`catalysts.py:48-74`): 파일별로 `SELECT … FROM disclosures` → concat → `rcept_no` 기준 `drop_duplicates(keep="last")`(66줄).
   파일 순서가 `dart_full.db → dart_2024.db → dart.db` 이므로 겹치는 접수는 마지막 파일 값이 남는다. `rcept_dt` 를 `%Y%m%d` 로 파싱하고
   실패는 NaT(67줄), NaT·`code` 결측 행은 버린다(68줄). `start`/`end` 는 포함 경계(69~72줄). `is_correction` 결측은 0으로 채운다(73줄).
   `(rcept_dt, code)` 로 정렬한다(74줄).
2. `catalyst_events` (`catalysts.py:87-95`): `report_nm` 마다 `classify_catalyst` 를 적용하고(91줄), 가족이 있고 `is_correction == 0` 인
   행만 남긴다(92줄). 정정 판정이 두 겹이다. 접두 `[기재정정]`(79줄)과 `is_correction` 열이다.
3. `classify_catalyst` (`catalysts.py:77-84`): 사전 순서대로 가족을 돌며, 포함 패턴 중 하나가 있고 제외 패턴이 하나도 없으면 그 가족을
   돌려준다. 첫 매칭이 이긴다.
4. `align_to_trading_days` (`catalysts.py:98-114`): `days.searchsorted(rcept_dt, side="left")`(106줄)로 **접수일 당일 또는 그 뒤 첫 거래일**을
   찾는다. `pos < len(days)` 인 것만 남긴다(107줄). 결과를 `(code, event_day)` 로 묶어 `family` 는 정렬된 고유 가족명을 `+` 로 잇고,
   `n_filings` 는 건수로 둔다(110~113줄).

**출력**
- `read_dart`: `rcept_no`·`rcept_dt`(datetime64)·`code`·`report_nm`·`material_type`·`is_correction`(int). `(rcept_dt, code)` 순서다.
- `catalyst_events`: `code`·`rcept_dt`·`family`·`report_nm`.
- `align_to_trading_days`: `code`·`event_day`(Timestamp)·`family`(str, `+` 결합)·`n_filings`(int). 행 하나가 (종목, 사건일) 하나다.
- 부수효과: sqlite 파일 읽기만 한다. 쓰기와 네트워크는 없다.

```
scalp-it dart*.db (disclosures)
   │ read_dart: concat → dedupe rcept_no(keep=last) → parse rcept_dt → [start,end]
   ▼
DART 목록 ──catalyst_events──> report_nm 패턴 분류 + is_correction==0
   ▼
호재 사건(code, rcept_dt, family)
   │ align_to_trading_days: searchsorted(left) → 접수일 이후(당일 포함) 첫 거래일
   ▼
(code, event_day) 집계: family="a+b", n_filings
   ▼
research/signals/catalyst_flow.build_events → 사건일 종가로 조건 판단 → 다음 거래일 시가 진입
```

## 4. 의존 관계

- import: 표준 `os`·`sqlite3`·`pathlib.Path`, 외부 `pandas`. 내부 모듈 의존은 없다.
- 이 파일을 쓰는 곳(grep `features.catalysts`, 3건):
  - `research/signals/catalyst_flow.py:20` — `align_to_trading_days`·`catalyst_events`·`read_dart` (`build_events`, 89~118줄)
  - `research/experiments/catalyst_flow_swing_gate.py:36` — `read_dart` (111줄에서 `read_dart()`, 기간 인자 없음)
  - `tests/test_swing_features.py:11`

## 5. 함수별 심층 리뷰

### `dart_db_paths` (43~45줄)
`SWING_DART_DBS` 가 있으면 `os.pathsep` 로 나누고 빈 문자열은 버린다. 없으면 기본 세 경로를 쓴다. 기본 경로가 사용자 홈의 다른 레포
(`~/git/scalp-it/data`)를 가리키므로, 이 레포만 클론한 환경(CI 등)에서는 파일이 없다. 그러면 `read_dart` 가 **조용히 빈 표**를
돌려준다(64~65줄). 빈 표를 받은 `build_events` 는 사건 0건으로 진행한다. 빈 응답을 성공으로 넘기는 경로다(아래 발견 #3).

### `read_dart` (48~74줄)
- 중복 제거가 날짜 파싱 앞에 있다(66줄). 같은 `rcept_no` 가 파일마다 다른 `rcept_dt` 를 가지면 마지막 파일 값이 남는다.
  scalp-it 사본끼리 값이 다를 일은 드물다고 보지만, 이 코드에서 확인되지는 않는다.
- `start`/`end` 는 `pd.Timestamp` 와 비교하므로 `YYYY-MM-DD` 와 `YYYYMMDD` 를 모두 받는다.
- `is_correction` 이 문자열 `"1"` 로 저장된 파일이면 `astype(int)` 가 변환한다. `"Y"` 같은 값이면 `ValueError` 가 난다(scalp-it 스키마는
  INTEGER, 테스트 `_dart_db` 도 INTEGER).
- `paths=[]` 를 넘기면 `paths or dart_db_paths()` 때문에 기본 경로로 대체된다. "아무 파일도 읽지 말라"는 표현이 불가능하다(사소함).

### `classify_catalyst` (77~84줄)
- 빈 문자열과 `None` 은 `None` 이다. 접두 `[기재정정]` 은 `None` 이다.
- 포함·제외는 부분 문자열 검사다. 테스트(`tests/test_swing_features.py:15-28`)가 대표 이름 12개를 고정한다: `(자율공시)` 꼬리 허용,
  `해지`·`처분`·`양도` 제외, 배당 미포함.
- 다른 정정 접두(`[첨부정정]`, `[발행조건확정]`, `[첨부추가]` 등)는 이 함수가 거르지 않는다. `catalyst_events` 에서는 `is_correction`
  열이 이를 막는다(scalp-it 판정은 `krx_news_client.is_correction` 에 위임한다). 그러나 `classify_catalyst` 를 단독으로 쓰면
  `[첨부정정]단일판매ㆍ공급계약체결` 이 `supply_contract` 로 분류된다. 독스트링 "정정 공시 … 는 None"(78줄)이 이 경우에는 틀린다.
- 패턴 사전의 순서가 우선순위다. 지금 세 가족의 패턴은 서로 겹치지 않아 순서 영향은 없다.

### `catalyst_events` (87~95줄)
- 빈 입력이면 열만 있는 빈 표를 돌려준다(89~90줄).
- `fam[keep].to_numpy()` 를 `insert` 하므로 인덱스 정렬 문제는 없다.
- `material_type` 은 버린다. 분류는 이름으로만 한다는 설계(8~10줄)와 일치한다.

### `align_to_trading_days` (98~114줄)
- **당일 포함 규약.** `side="left"` 라서 접수일이 거래일이면 사건일은 그날이다. 그날 종가까지 보고 다음 날 시가에 사므로, 장후
  공시는 제때 반영되고 장중 공시는 반응 일부를 놓친다(독스트링 12~14줄과 일치). 주말·휴일 접수는 다음 거래일로 간다.
  테스트가 토요일 접수 → 월요일을 고정한다(`tests/test_swing_features.py:55-67`).
- **하한 쪽 처리(발견 #1).** 107줄은 `pos < len(days)` 로 **마지막 거래일 뒤**만 버린다. 첫 거래일 **앞** 접수는 `pos = 0` 이 되어
  `days[0]` 하루로 몰린다. 독스트링(99줄)도 "마지막 거래일 뒤는 버린다"고만 적는다. 실제 호출 경로를 보면
  `catalyst_flow_swing_gate.py:111-112` 는 `read_dart()`(2016-09~ 전체)를 `load_panels(con, start="2023-06-01")` 패널에 맞춘다.
  그 결과 2016~2023-05 의 모든 호재 사건이 2023-06-01 하루의 사건으로 합쳐지고, `n_filings` 가 수백 건까지 부풀 수 있다. 다행히
  `build_events` 가 `event_lo = "2024-01-22"` 로 다시 자르므로(`research/signals/catalyst_flow.py:93`, PREREG 37줄) 현재 결과에는
  들어가지 않는다. 함수 계약 자체가 잠재 결함이다. `event_lo` 를 패널 시작 근처로 잡는 다음 호출자는 가짜 대량 사건일을 받는다.
- `trading_days` 를 `sorted()` 로 정렬하지만 중복은 지우지 않는다. 중복 날짜가 있어도 `side="left"` 라 첫 위치가 잡혀 결과는 같다.
- 집계 `lambda s: "+".join(sorted(set(s)))` 에서 같은 가족이 두 번 나오면 이름은 하나만 남고 `n_filings` 는 2가 된다.
  가족 수와 공시 수를 분리해 보존한다(의도된 동작).
- `ok` 로 거른 뒤 `ev` 가 비면 빈 표를 `groupby…agg` 한다. pandas 는 빈 결과를 돌려주지만 열 dtype 은 object 가 될 수 있다.
  하류 `build_events` 는 비교만 하므로 문제는 없다고 본다(실행 확인 안 함).

### 시점 안전성 총평
- 정보 시점: `rcept_dt` 는 DART 접수일이다. 사건일 당일 종가로 판단하고 다음 날 시가에 진입하는 규약 아래에서 미래 정보는 없다.
- 정정 공시를 모두 버리므로, 원 공시가 "공급계약 체결"이고 뒤에 금액이 크게 하향 정정돼도 원 사건은 남는다. 정정 내용(호재 약화)은
  반영되지 않는다. 이는 미래 정보가 아니라 정보 손실이다. 정정 시점의 정보를 쓰지 않는 쪽이라 룩어헤드 위험은 없다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/features/catalysts.py:106-107` | 첫 거래일 **앞** 접수는 버려지지 않고 `days[0]` 로 몰린다(`pos=0`). `read_dart()` 전체(2016~)를 2023-06 시작 패널에 맞추는 실제 호출(`research/experiments/catalyst_flow_swing_gate.py:111-112`)에서 7년치 사건이 하루에 합쳐진다. 지금은 `research/signals/catalyst_flow.py:93` 의 `event_lo` 필터가 가려 준다. | `ok = (pos < len(days)) & (rcept_dt >= days[0])` 처럼 하한도 버리거나, 독스트링에 "호출자가 `start` 로 잘라 넘긴다"를 명시하고 위반 시 `ValueError` 를 낸다. 하한 밖 접수 테스트를 추가한다. |
| 2 | Low | `src/swing_it/features/catalysts.py:78-80` | `classify_catalyst` 는 `[기재정정]` 만 거른다. `[첨부정정]`·`[발행조건확정]` 등은 단독 호출 시 호재로 분류된다. `catalyst_events` 경로는 `is_correction` 열 덕에 안전하다. | 독스트링을 "기재정정 접두만 거른다. 정정 판정은 `is_correction` 열"로 고치거나, `[` 로 시작하는 접두 전체를 거른다. |
| 3 | Low | `src/swing_it/features/catalysts.py:56-58, 64-65` | 기본 경로가 다른 레포(`~/git/scalp-it/data`)다. 파일이 하나도 없으면 빈 표를 돌려줘 사건 0건 실험이 조용히 돈다. | 모든 경로가 없을 때 경고하거나 `FileNotFoundError` 를 내는 옵션(`require=True`)을 둔다. |
| 4 | Info | `src/swing_it/features/catalysts.py:66` | `rcept_no` 중복 제거가 `keep="last"` 라 파일 순서(`dart.db` 가 마지막)가 우선순위다. 사본 간 값 불일치를 검사하지 않는다. | 필요하면 중복 `rcept_no` 의 `rcept_dt`·`report_nm` 불일치 건수를 보고한다. |

## 7. 테스트 커버리지

`tests/test_swing_features.py`:
- `test_classify_catalyst`(31줄, 12개 매개변수): 세 가족의 포함·제외, `[기재정정]` 거부, 빈 문자열·None.
- `test_read_dart_merges_files_and_dedupes`(44줄): 두 파일 병합, `rcept_no` 중복 제거, 없는 파일 건너뛰기, `is_correction=1` 제외.
- `test_align_to_trading_days_rolls_weekend_and_merges`(55줄): 주말 → 월요일, 같은 사건일 병합(`buyback+capex`, `n_filings=2`), 마지막 거래일 뒤 제거.

덮지 않는 경로:
- 첫 거래일 앞 접수(발견 #1). 테스트에 없어 `days[0]` 로 몰리는 동작이 고정되지도 금지되지도 않았다.
- `read_dart` 의 `start`/`end` 필터, `SWING_DART_DBS` 환경변수, 기본 경로가 모두 없을 때의 동작.
- `[첨부정정]` 등 다른 정정 접두.
