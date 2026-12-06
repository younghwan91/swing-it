# `src/swing_it/features/flows.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 34줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

스윙 신호의 수급 축이다. 외국인+기관 순매수 수량 패널과, 그것을 같은 날 거래량으로 나눈 비율을 만든다. 커밋 33d05e7(2026-10-08)에서
`catalysts.py`·`technical.py` 와 함께 들어왔다.

독스트링이 밝힌 규약:
- 3~5줄: 2026-08-16 에 옛 flow 모듈이 생존편향 경로라 지워졌고, 이 모듈이 그 뒤 처음 다시 두는 수급 피처다. 입력은 **반드시**
  `storage.read_supply_demand` 정문 결과여야 한다. 외국인·기관은 네이버 폐지 백필에도 있어 상장폐지 종목을 담을 수 있다.
  개인·기관세부는 키움 전용이라 생존편향이 생기므로 쓰지 않는다.
- 7~8줄 **단위**: 투자자 열은 순매수 **수량(주)** 이고 금액이 아니며 분할 미조정이다. 그래서 같은 날 거래량으로 나눈 비율로만 비교한다.
- 10줄: **NULL 은 모름, 0 은 없음**. 외국인·기관 중 하나라도 NULL 이면 결과도 NaN 이다.

레포 `CLAUDE.md` 데이터 함정("주체 열은 금액이 아니라 순매매 수량", "0 은 0 또는 미보고", "폐지 종목은 기관·외국인만 있고 나머지는
NULL")과 일치한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `smart_money_net` | 함수 | `(sd: pd.DataFrame) → pd.DataFrame` | `KeyError`(열 누락), `ValueError`(`(code,date)` 중복 시 pivot) | 18 |
| `net_to_volume` | 함수 | `(net: pd.DataFrame, volume: pd.DataFrame) → pd.DataFrame` | — | 31 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

**입력**
- `sd`: `read_supply_demand(con, cols=("code","date","foreign_","institution"), start=…)` 결과(`research/signals/catalyst_flow.py:66`).
  `foreign_`·`institution` 은 순매수 수량(주, 정수 또는 NULL)이다. `date` 는 문자열 또는 date 다. `(code, date)` 는 PK 다.
- `volume`: 날짜×종목 와이드 거래량 패널. 실제 호출자는 `read_prices` 의 `daily_bars_adjusted.volume` 을 피벗한 뒤 0 을 NaN 으로 바꾼 것이다
  (`catalyst_flow.py:64-65, 78`). `storage.read_prices` 독스트링은 이 표의 `volume` 이 **분할 미조정**이라고 적는다. 수급 수량도 미조정이므로
  같은 날 비율은 단위가 맞는다.

**처리**
1. `smart_money_net` (18~28줄): 필요한 네 열만 복사하고 `date` 를 datetime 으로 바꾼다. `net = foreign_ + institution` 은 pandas 덧셈이라
   NaN 이 전파된다(25줄). `pivot(index="date", columns="code", values="net")` 으로 날짜×종목 와이드를 만든다. 주석(27줄)대로 `pivot_table` 을
   쓰지 않는다. `pivot_table` 은 전부 NaN 인 행을 지우는데, 그러면 "모름"이 "행 없음"으로 바뀐다. 날짜로 정렬한다.
2. `net_to_volume` (31~34줄): `volume.reindex_like(net)` 로 축을 맞추고, `vol > 0` 이 아닌 칸(0·음수·NaN)을 NaN 으로 만든 뒤 나눈다.

**출력**
- `smart_money_net`: 인덱스 `date`(datetime64), 열 `code`, 값 float(순매수 주식 수). NULL 이 섞인 칸은 NaN 이다.
- `net_to_volume`: 같은 모양의 비율(무차원). 대략 −1~+1 범위지만 상한은 없다(같은 날 거래량보다 순매수가 클 수는 없으므로 실무상 |x| ≤ 1).
- 부수효과 없음.

```
read_supply_demand (foreign_, institution; 주 수량, NULL=모름)
   │ smart_money_net: foreign_ + institution (NaN 전파) → pivot(date × code)
   ▼
net (date × code, 주)
   │ net_to_volume: / volume.reindex_like(net).where(vol > 0)
   ▼
flow_ratio (date × code, 무차원)  ──> catalyst_flow.feature_frame["flow_ratio"]
```

## 4. 의존 관계

- import: `pandas` 만.
- 이 파일을 쓰는 곳(grep `features.flows`, 2건):
  - `research/signals/catalyst_flow.py:21` — `smart_money_net`(67줄), `net_to_volume`(85줄)
  - `tests/test_swing_features.py:13`

## 5. 함수별 심층 리뷰

### `smart_money_net` (18~28줄)
- **NULL 의미 보존**: 25줄 덧셈은 `skipna` 가 없는 원소 연산이라 한쪽 NULL 이면 NaN 이다. 테스트
  `test_smart_money_net_keeps_null_unknown`(`tests/test_swing_features.py:79`)이 고정한다.
- **0 의 의미**: `CLAUDE.md` 는 "0 은 0 또는 미보고"라고 적는다. 이 함수는 0 을 그대로 0 으로 쓴다. 미보고 0 이 섞이면 순매수 0 으로 읽힌다.
  호출자의 `require_flow` 조건 `net > 0`(`catalyst_flow.py:114`)에서 미보고 0 은 "순매수 아님"으로 판정되어 사건이 빠진다. 보수적 방향이다.
- **dtype**: `foreign_` 이 정수형이고 NULL 이 없으면 결과는 int64 피벗이다. 피벗 과정에서 빈 칸이 생기면 float 가 된다. 하류는 float 연산이라 문제없다.
- **중복 키**: `pivot` 은 `(date, code)` 중복이면 `ValueError` 다. PK 라 정상 데이터에서는 일어나지 않는다. 키움·네이버 두 소스의
  같은 (code, date) 가 정문에서 합쳐지는 방식은 `read_supply_demand` 소관이다.
- **거래일 정렬**: 수급 표에만 있는 날짜(가격 패널에 없는 날)도 행으로 남는다. 호출자가 `reindex(index=close.index, columns=close.columns)`
  로 맞춘다(`catalyst_flow.py:67`). 이 함수는 정렬 책임을 지지 않는다.

### `net_to_volume` (31~34줄)
- `volume.reindex_like(net)`: `net` 의 축이 기준이다. `volume` 에만 있는 날짜·종목은 버려지고, `net` 에만 있는 칸은 NaN 이 된다.
  독스트링 "두 패널은 같은 축으로 정렬해 넣는다"(32줄)와 일치한다.
- 거래량 0(거래정지)·결측은 NaN 이다(34줄).
- **애프터마켓 오염**: `CLAUDE.md` 는 2026-09-14 이후 `daily_bars(_adjusted)` 의 거래량에 애프터마켓·NXT 체결이 섞였다고 적는다.
  분모가 부풀면 비율이 0 쪽으로 줄어든다. 수급 표(`supply_demand`)가 같은 시간대를 포함하는지는 이 코드에서 확인되지 않는다.
  실제 호출자 PREREG 의 사건 창은 `event_hi = "2026-09-23"`(`research/signals/catalyst_flow.py:38`)이고, 가격은 `read_prices(con)` 으로
  `end` 없이 읽는다(`catalyst_flow.py:60`). 그래서 2026-09-14~09-23 의 사건은 오염된 거래량·종가로 계산된다. 이 모듈의 결함은 아니지만,
  피처 모듈 독스트링에 경고가 없어 다음 호출자도 같은 함정에 빠질 수 있다(발견 #1).
- 분할일: 수량과 거래량이 모두 미조정이라 같은 날 비율은 분할 앞뒤로 일관된다. 다중일 합계를 미조정 수량으로 만들면 분할 전후가
  섞이는데, 이 함수는 같은 날 비율만 만든다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/features/flows.py:7-8, 31-34` | 분모 거래량이 2026-09-14 이후 애프터마켓 체결로 오염됐다는 경고가 없다. 실제 호출자(`research/signals/catalyst_flow.py:38, 60`)는 `event_hi=2026-09-23`, `read_prices` 의 `end` 없이 오염 구간을 읽는다. | 독스트링에 "2026-09-14 이후 거래량은 `krx_session.patch_prices`(fcs) 로 정규장 재구성하거나 `read_prices(end=…)` 로 자를 것"을 적는다. 호출자 쪽 `event_hi` 는 별도 검토 대상이다. |
| 2 | Info | `src/swing_it/features/flows.py:25` | 수급 0 은 "0 또는 미보고"(`CLAUDE.md`)인데 그대로 0 으로 쓴다. 호출자 `net > 0` 조건에서는 보수적으로 작용한다. | 미보고 0 비중을 기간별로 재 보고서에 남기면 해석에 도움이 된다. |

## 7. 테스트 커버리지

`tests/test_swing_features.py:79-88` `test_smart_money_net_keeps_null_unknown`:
- 외국인 NULL → net NaN(0 아님).
- `net_to_volume` 비율 값, 거래량 0 → NaN, 수급 행이 없는 종목-일 → NaN.

덮지 않는 경로:
- `(code, date)` 중복 입력(`pivot` 의 `ValueError`).
- `volume` 축이 `net` 과 다를 때 `reindex_like` 의 결과.
- 폐지 종목(네이버 백필, 기관·외국인만 존재) 행의 처리.
