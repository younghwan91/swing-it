# `src/swing_it/features/volatility.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 80줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

저변동성 이상현상(low-vol anomaly)의 원재료인 후행 실현변동성 패널을 만든다. 독스트링 3~5줄: 후행 수익률 변동성으로 순위를 매기고,
가장 잔잔한 종목은 롱, 가장 변동성 큰 "로또" 종목은 숏인 달러중립 북을 든다(`swing_it.strategies.lowvol`).

정확성 성질은 **no look-ahead** 하나다(7~10줄). 날짜 `d` 의 변동성은 `d` 에서 끝나는 `window` 세션의 일간 수익률 표준편차이고, `d` 종가에
알 수 있다. 전략은 `t+1` 에 진입한다.

출처(13~15줄): scalp-it `scalp_it.lowvol`(팩터 배치 노트 #31)을 옮겼다. 별도 십분위 시뮬레이터 대신 엔진의 rank-tilt 회계를 재사용하려고
swing-it 피처 패널로 다시 표현했다. 창 60일은 scalp-it 노트 #31 의 사전등록값이다(22~24줄).

`strategies/lowvol.py` 독스트링 16~21줄은 이 팩터를 "ported candidate, 이 레포의 사전등록 배터리로 재판정되지 않음"으로 둔다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `VOL_WINDOW` | 상수 `int` | `60` (거래일) | — | 24 |
| `realized_vol_panel` | 함수 | `(prices: DataFrame, *, window: int=VOL_WINDOW, close_col: str="close") → DataFrame[code, date, vol]` | `KeyError`(열 누락) | 27 |
| `lowvol_signal_panel` | 함수 | `(prices: DataFrame, *, window: int=VOL_WINDOW, close_col: str="close") → DataFrame[code, date, signal]` | 같음 | 62 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

**입력**
- `prices`: 롱 `code`·`date`·`close_col`. 독스트링(40~41줄)은 키움이 종가 부호로 그날 방향을 표시할 수 있어 절댓값을 쓴다고 적는다.
  호출자 `strategies/lowvol.py:98, 126` 은 백테스트에 넘긴 `prices` 를 그대로 넘긴다. 분할조정 여부는 호출자가 정한다
  (`storage.read_prices` 기본은 `daily_bars_adjusted`).

**처리** (`realized_vol_panel`, 50~59줄)
1. 세 열만 복사하고, `code`·`date` 를 문자열로, 종가를 절댓값으로 바꾼다(50~53줄).
2. `(code, date)` 정렬(54줄). 날짜가 문자열이므로 사전식 정렬이다. `YYYY-MM-DD` 나 `YYYYMMDD` 한 형식이면 시간 순서와 같다.
3. 종목별 `pct_change()`(55줄): **행 기준** 직전 행 대비 수익률이다.
4. 종목별 `rolling(window, min_periods=window).std(ddof=1)`(56~58줄): 후행 창, 현재 행 포함이다.
5. `vol` NaN 행(워밍업)을 **버리고** 반환한다(59줄).

`lowvol_signal_panel`(78~80줄): `signal = −vol`.

**출력**
- 롱 `code`(str)·`date`(str)·`vol`(float, 일간 수익률 표준편차, 연환산 안 함). 워밍업 행은 없다.
- `lowvol_signal_panel`: `code`·`date`·`signal`(= −vol, 클수록 잔잔).
- 부수효과 없음.

```
prices(code, date, close) ─abs─> sort(code, date)
   │ groupby(code).pct_change()        (행 기준 직전 대비)
   │ groupby(code).rolling(60, min=60).std(ddof=1)   (d 포함 후행)
   ▼
dropna → (code, date, vol)  ──> lowvol_signal_panel: signal = −vol
   ▼
strategies.lowvol.rank_tilt_backtest (t+1 진입)
```

## 4. 의존 관계

- import: `pandas` 만.
- 이 파일을 쓰는 곳(grep `features.volatility`, 3건 + 함수명 grep):
  - `src/swing_it/strategies/lowvol.py:33` — `VOL_WINDOW`, `realized_vol_panel`(98, 126줄)
  - `src/swing_it/strategies/lowvol.py:6` — 독스트링 참조(`lowvol_signal_panel`)
  - `tests/test_volatility.py:8`
- `lowvol_signal_panel` 은 테스트 외 호출자가 없다(grep).

## 5. 함수별 심층 리뷰

### `realized_vol_panel` (27~59줄)

**시점 안전.** pandas `rolling` 은 후행 창이고 `pct_change` 는 과거 방향이다. `d` 행 값은 `d` 종가까지만 쓴다. 테스트
`test_vol_is_lookahead_safe_warmup_is_nan_free_output`(`tests/test_volatility.py:24`)이 첫 값이 21번째 세션(창 20)임을 고정한다.

**행 기준 창의 의미.**
- 롱 입력에 거래정지일 행이 **없으면**(가격 표에 행 자체가 없으면) `pct_change` 가 정지 전 마지막 종가와 재개일 종가를 이어 한 행의
  수익률로 만든다. 여러 날의 변동이 하루로 압축된다. 창 60 "행"이 60 거래일보다 긴 달력 구간을 덮는다.
- 정지일 행이 **있고** 종가가 이월되면(거래량 0) 수익률 0 이 창에 들어가 변동성이 낮게 나온다. 장기 정지 종목이 "가장 잔잔한" 종목으로
  롱 쪽 상위에 오를 수 있다. 롱이 거래 불가 종목을 고르게 되는 것이다. 이 함수는 둘 중 어느 쪽인지 구분하지 않는다(발견 #2).
- 종목별 groupby 라 종목 간 오염은 없다.

**독스트링과 실제 반환의 불일치(발견 #1).** 47~48줄은 "`vol` is the trailing daily return std (`NaN` during warm-up). One row per input
(code, date)"라고 적는다. 실제로는 59줄 `dropna(subset=["vol"])` 가 워밍업 행을 버리므로 입력보다 행이 적고 NaN 이 없다. 테스트 이름
(`…_warmup_is_nan_free_output`)과 테스트 본문은 dropna 동작을 고정한다. 독스트링 43줄 "a code's first `window` sessions yield `NaN`"도 같은 모순이다.
워밍업 외에도 `close` 가 NaN 인 행이 있으면 창이 끊겨 그 뒤 `window` 행이 NaN 이 되고, 그 행들도 사라진다.

**절댓값**(53줄): 키움 원시 표의 부호 표시 관례다. `daily_bars_adjusted` 의 종가가 양수라면 영향이 없다. 종가 0 이면 다음 행 `pct_change`
가 inf 가 된다(0으로 나눔). `std` 에 inf 가 들어가면 NaN 이다. 종가 0 은 정상 데이터에서는 없다고 본다(확인 필요).

**날짜 형식**(52, 54줄): 문자열 정렬이다. 한 입력에 `YYYYMMDD` 와 `YYYY-MM-DD` 가 섞이면 순서가 깨진다. `read_prices` 결과는 한 형식이다.

**오염 구간**: 2026-09-14 이후 종가에는 애프터마켓 체결이 섞였다(`CLAUDE.md`). 그 구간을 포함하면 변동성이 왜곡된다. 이 함수는
날짜를 검사하지 않는다.

**성능**: `groupby(...).transform(lambda …)` 는 종목마다 파이썬 람다를 부른다. 2,500 종목이면 느리지만 정확성 문제는 아니다.
`groupby().rolling()` 벡터 경로로 바꿀 수 있다.

### `lowvol_signal_panel` (62~80줄)
- 부호만 뒤집는다. 엔진 rank-tilt 의 "상위 순위 = 롱" 관례에 맞춘다.
- 독스트링(72~73줄)은 `lowvol_backtest` 에 넣으라고 하지만, `strategies/lowvol.py` 는 이 함수가 아니라 `realized_vol_panel` 을 직접 부른다
  (33, 98, 126줄). 테스트 외 호출자가 없다.

### 실행 가능성 관점(Info)
이 팩터의 기본 형태는 달러중립 롱숏이다(4~5줄). 레포 `CLAUDE.md` 는 "알파는 실행 가능한 형태로만 주장한다. 롱온리"라고 적는다.
`strategies/lowvol.py` 에 `long_only` 인자가 있으므로 피처 모듈의 결함은 아니다. 다만 독스트링이 숏 레그를 전제로 설명한다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/features/volatility.py:42-48, 59` | 독스트링은 "워밍업은 NaN, 입력 (code,date)마다 한 행"이라 하지만 59줄이 NaN 행을 버린다. 행 수가 입력보다 적다. | 독스트링을 "워밍업·결측 창 행은 제외"로 고친다(테스트가 dropna 를 고정하므로 코드는 그대로 둔다). |
| 2 | Low | `src/swing_it/features/volatility.py:55-58` | 창·수익률이 행 기준이다. 정지일 행이 없으면 정지 구간 수익이 하루로 압축되고, 이월 종가 행이 있으면 수익률 0 이 들어가 장기 정지 종목이 "가장 잔잔한" 롱 후보가 된다. | 거래량 0 인 날을 NaN 으로 만들거나(호출자 `catalyst_flow.feature_frame` 방식), 창 안 유효 거래일 수를 함께 내 하한을 건다. |
| 3 | Info | `src/swing_it/features/volatility.py:62-80` | `lowvol_signal_panel` 은 테스트 외 호출자가 없다. 독스트링이 가리키는 `lowvol_backtest` 는 `realized_vol_panel` 을 직접 쓴다. | 유지 이유가 없으면 삭제하거나, `strategies/lowvol.py` 가 이 함수를 쓰게 한다. |
| 4 | Info | `src/swing_it/features/volatility.py:50-59` | 2026-09-14 이후 오염 종가를 막는 장치가 없다(순수 함수). | 독스트링에 오염 구간 경고를 적는다. |

## 7. 테스트 커버리지

`tests/test_volatility.py`(46줄):
- `test_vol_is_lookahead_safe_warmup_is_nan_free_output`(24줄): 첫 정의 날짜 = 21번째 세션(창 20), NaN 없음, 값 양수.
- `test_higher_vol_code_has_higher_realized_vol`(34줄): 두 배 변동성 종목의 평균 vol 이 크다.
- `test_signal_is_negative_vol`(41줄): `signal == −vol`.

덮지 않는 경로:
- 부호 있는 종가(절댓값 처리).
- 결측·정지 행이 섞인 입력(발견 #2).
- 종가 0 → inf 수익률.
