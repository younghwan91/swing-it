# `src/swing_it/features/technical.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 30줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

스윙 신호의 가격 축(이동평균·수익률·유동성)을 만드는 공용 테크니컬 패널이다. 독스트링 3~4줄에 따르면 그전까지 MA·RSI 가
`research/signals/pullback_swing.py` 안에만 있었고, 스윙 연구가 늘어날 자리라 `src` 로 올렸다. 커밋 33d05e7(2026-10-08)에서 들어왔다.

규약(6~8줄):
- **시점 안전**: 날짜 `d` 행의 값은 `d` 종가까지로 계산된다. 전략은 `d+1` 에 진입한다.
- 입력·출력은 날짜×종목 와이드 패널이다.
- 가격은 반드시 분할조정 패널(`daily_bars_adjusted`, `storage.read_prices` 기본)이어야 한다.

참고: 독스트링 7줄은 입력 모양을 "`engine.panels.panel_pivot` 결과 모양"이라고 적는다. 그러나 실제 호출자는 `engine.panels` 의 pivot 이
종목×날짜(전치) 모양이라서 직접 날짜×종목으로 편다고 적는다(`research/signals/catalyst_flow.py:63`). 독스트링의 모양 기준과 실제가 다르다(발견 #2).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `moving_average` | 함수 | `(close: pd.DataFrame, window: int, *, min_periods: int \| None = None) → pd.DataFrame` | `ValueError`(window ≤ 0 등 pandas 검사) | 16 |
| `simple_return` | 함수 | `(close: pd.DataFrame, periods: int = 1) → pd.DataFrame` | — | 22 |
| `average_trade_value` | 함수 | `(trade_value: pd.DataFrame, window: int = 20) → pd.DataFrame` | 같음 | 28 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

**입력**
- 날짜×종목 와이드 DataFrame. 인덱스는 거래일(오름차순이어야 한다. 함수가 정렬하지 않는다), 열은 종목 코드, 값은 float.
- `close`: `daily_bars_adjusted.close`(원, 분할조정). `trade_value`: `daily_bars(_adjusted).trade_value`(**백만원**, `CLAUDE.md`,
  `storage.py:205` "거래대금은 가격조정과 무관").
- 실제 호출자 `research/signals/catalyst_flow.py:76-86`:
  - `simple_return(close, 1)`, `simple_return(close, 5)`: 거래정지일(거래량 0)을 NaN 으로 만든 `close` 를 쓴다(78~79줄).
  - `moving_average(p.close, ma_window)`: 원래 `close`(정지일 이월 종가 포함)를 쓴다(83줄).
  - `average_trade_value(p.trade_value, 20)`.

**처리**
- `moving_average`(19줄): `close.rolling(window, min_periods=min_periods or window).mean()`. 행 기준 창이고, 창 안의 비결측 값 수가
  `min_periods` 이상일 때만 값이 있다.
- `simple_return`(24~25줄): `close / close.shift(periods).where(prev > 0) − 1`.
- `average_trade_value`(30줄): `rolling(window, min_periods=window).mean()`.

**출력**
- 입력과 같은 인덱스·열의 DataFrame(float). 워밍업 구간과 결측이 섞인 창은 NaN 이다.
- 부수효과 없음.

```
daily_bars_adjusted → pivot(date × code)
   close ──moving_average(window)──> MA_d   (d 종가까지)
   close ──simple_return(k)─────────> C_d / C_{d-k} − 1
   trade_value(백만원) ──average_trade_value(20)──> ADV20_d
                                             ▼
                   사건일 d 판단 → d+1 시가 진입 (catalyst_flow)
```

## 4. 의존 관계

- import: `pandas` 만.
- 이 파일을 쓰는 곳(grep `features.technical`, 2건):
  - `research/signals/catalyst_flow.py:22` — `average_trade_value`·`moving_average`·`simple_return`(`feature_frame`, 76~86줄)
  - `tests/test_swing_features.py:14`

## 5. 함수별 심층 리뷰

### `moving_average` (16~19줄)
- **시점 안전**: pandas `rolling` 은 후행 창(현재 행 포함, 과거 방향)이다. `d` 행은 `d` 종가까지만 쓴다. 테스트
  `test_technical_is_point_in_time`(`tests/test_swing_features.py:70`)이 고정한다.
- **`min_periods or window`**(19줄): `min_periods=0` 을 넘기면 `0 or window` 가 `window` 가 되어 요청이 무시된다. 0 을 쓸 일은 드물지만
  `is None` 비교가 정확하다(발견 #3).
- **행 기준 창**: 와이드 패널의 행은 패널 전체의 거래일 합집합이다. 종목이 정지돼 NaN 인 날이 있으면 그 창은 `window` 개를 못 채워 이후
  `window` 일 동안 NaN 이다. 호출자는 정지일 이월 종가가 든 원래 `close` 를 넘기므로 이 경로에서는 MA 가 끊기지 않는다.
  대신 이월 종가가 평균에 들어간다(정지 기간이 길면 MA 가 납작해진다).
- **상장 직후**: `min_periods=window` 기본이라 상장 후 `window` 일 전에는 NaN 이다. 독스트링(17~18줄)의 의도("짧은 이력으로 추세 위가
  켜지지 않게")와 일치한다.

### `simple_return` (22~25줄)
- 직전 값이 0·음수·결측이면 NaN 이다(25줄). 현재 값 NaN 도 NaN 이다.
- `shift(periods)` 는 **행** 이동이다. 패널에 그 종목의 결측 행이 있으면 `k` 거래일 수익률이 아니라 "k 행 전 값 대비"가 된다. 앞 행이
  NaN 이면 결과도 NaN 이므로 잘못된 값이 나오지는 않고 값이 비어 버린다. 호출자는 정지일을 NaN 으로 만든 `close` 를 넘기므로 정지 직후
  `k` 일 수익률은 NaN 이다(보수적).
- 분할조정 가격이 전제다. 원가격이면 분할일에 가짜 급락이 생긴다. 함수는 이를 검사하지 않는다(독스트링 8줄 규약).

### `average_trade_value` (28~30줄)
- 단위를 바꾸지 않는다(백만원 그대로, 29줄). `ADV 10억 = 10_000`, `CLAUDE.md` 의 "`trade_value` 단위는 백만원" 함정과 맞다.
- 거래정지일의 `trade_value` 가 0 이면 평균에 0 으로 들어가 ADV 가 낮아진다(보수적). NaN 이면 창이 끊긴다.
- 네이버 폐지 백필 행의 `trade_value` 는 `close*volume/1e6` 근사다(`storage.py:102-103` 주석). 폐지 종목 ADV 는 근사치다.

### 데이터 오염 구간
`CLAUDE.md`: 2026-09-14 이후 `daily_bars(_adjusted)` 의 고가·저가·종가·거래량에 애프터마켓 체결이 섞였다. 시가만 정상이다.
이 모듈의 세 함수 모두 종가 또는 거래대금을 쓴다. 거래대금 오염 여부는 `CLAUDE.md` 에 명시되지 않았다(확인 필요). 실제 호출자는
`event_hi = "2026-09-23"`(`research/signals/catalyst_flow.py:38`)으로 오염 구간을 포함하고, `read_prices(con)`(`catalyst_flow.py:60`)을
`end` 없이 부른다. `read_prices` 의 `end` 인자는 2026-09-14 이상이면 거부하는데(`storage.py` `read_prices` 독스트링), `end=None` 이면 검사하지
않는다. 이 모듈은 순수 함수라 막을 수 없지만, 독스트링에 경고가 없다(발견 #1).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/features/technical.py:6-8` | 시점 안전 규약은 적었지만 2026-09-14 이후 종가 오염 경고가 없다. 유일한 호출자(`research/signals/catalyst_flow.py:38, 60`)가 오염 구간(~2026-09-23)을 `end` 없이 읽는다. | 독스트링에 "2026-09-14 이후 종가·거래량은 `krx_session.patch_prices`(fcs)로 정규장 재구성 필요"를 적는다. 호출자 쪽은 `read_prices(end=…)` 를 쓰도록 별도 정리한다. |
| 2 | Low | `src/swing_it/features/technical.py:7` | 입력 모양을 "`engine.panels.panel_pivot` 결과 모양"이라 적었지만, 호출자 주석(`research/signals/catalyst_flow.py:63`)은 그 pivot 이 종목×날짜(전치)라서 직접 편다고 한다. 모양 기준이 서로 다르다. | 독스트링을 "날짜×종목(인덱스=거래일 오름차순)"으로 고쳐 적는다. |
| 3 | Low | `src/swing_it/features/technical.py:19` | `min_periods or window` 는 `min_periods=0` 을 무시한다. | `window if min_periods is None else min_periods`. |
| 4 | Info | `src/swing_it/features/technical.py:19, 24, 30` | 창·shift 가 행 기준이라 패널에 종목 결측 행이 있으면 "k 거래일"이 아니라 "k 행"이다. 결측이 NaN 으로 전파되어 틀린 값은 아니고 값이 빈다. | 독스트링에 행 기준임을 적는다. |

## 7. 테스트 커버리지

`tests/test_swing_features.py:70-76` `test_technical_is_point_in_time`:
- `moving_average(close, 3)`: 워밍업 NaN, 3번째 행 값.
- `simple_return(close, 1)`: 값 하나.
- `average_trade_value(close, 2)`: 워밍업 NaN, 값 하나.

덮지 않는 경로:
- 직전 값 0·음수 → NaN(`simple_return` 25줄의 `where(prev > 0)`).
- 결측 행이 섞인 패널에서의 창 동작.
- `min_periods` 인자.
