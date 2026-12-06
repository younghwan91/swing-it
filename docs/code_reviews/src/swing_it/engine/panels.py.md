# `src/swing_it/engine/panels.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 179줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.
> `krx_quant_core/backtest/panels.py:N` 인용은 설치본 0.7.0(`/home/young/git/swing-it/.venv/lib/python3.13/site-packages/krx_quant_core/backtest/panels.py`) 기준이다.

## 1. 역할

긴(`code`/`date`/값) 프레임을 `code × date` numpy 패널로 바꾸는 관례를 한곳에 둔다. docstring(1–13행)에 따르면:

- 모든 실험이 같은 방식(abs·재인덱스)으로 피벗하게 해서 관례가 갈라지지 않게 한다.
- 내용 기반 세션 캐시로 파라미터 스윕이 같은 DB 프레임을 한 번만 피벗하게 한다.
- 시장 공통 피벗(`panel_pivot`·`forward_returns`·`lookup_panel`·`adv_panel`)은 krx-quant-core 에 있고 여기서 재수출한다. PEAD 전용(`yoy_panels`·`resolve_signal`)과 캐시(`PanelCache`·`price_arrays`)는 소비자 프로세스가 상태를 가져야 하므로 swing-it 에 남는다.

`price_arrays`(158–179행) docstring 은 "아홉 벌의 같은 여섯 줄이 축을 어느 프레임에서 가져오는지 서로 달라졌다"는 이력을 적는다. 이 함수가 그 관례를 하나로 묶은 것이다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `panel_pivot` | 함수(재수출) | `(prices: DataFrame, value: str)` → `DataFrame`(code×date, abs) | 열 누락 `KeyError` | 23–28 import; 정본 `krx_quant_core/backtest/panels.py:21` |
| `forward_returns` | 함수(재수출) | `(df, base_date: str, eval_date: str)` → `Series "fwd_ret"` | 날짜 열 없으면 `KeyError` | 23–28; 정본 `:26` |
| `lookup_panel` | 함수(재수출) | `(panel: DataFrame, value: str, codes, dates)` → `ndarray`(abs 안 함) | 열 누락 `KeyError` | 23–28; 정본 `:35` |
| `adv_panel` | 함수(재수출) | `(prices, *, window: int=20)` → `DataFrame[code, date, adv]`(당일 포함) | 열 누락 `KeyError` | 23–28; 정본 `:43` |
| `ffill_axis1` | 함수 | `(C: ndarray)` → `ndarray`(float64, 날짜 방향 앞 채움) | 1차원 입력이면 `IndexError` | 46 |
| `yoy_panels` | 함수 | `(earnings_panel: DataFrame, codes, dates)` → `(yoy: ndarray, age: ndarray)` | `yoy` 열 누락 `KeyError` | 54 |
| `resolve_signal` | 함수 | `(earnings_panel, signal_panel: DataFrame\|None, codes, dates)` → `(sig: ndarray, age: ndarray)` | 동일 | 70 |
| `PanelCache` | 클래스 | `__init__(maxsize: int=4)`; `.panel_pivot(prices, value) → DataFrame`; `.clear()`; 속성 `maxsize, hits, misses` | — | 102 |
| `PANEL_CACHE` | 모듈 전역 `PanelCache` | `PanelCache()`(maxsize 4) | — | 136 |
| `cached_panel_pivot` | 함수 | `(prices: DataFrame, value: str)` → `DataFrame` | 동일 | 139 |
| `PriceArrays` | frozen dataclass | 필드 `C: ndarray`, `V: ndarray`, `codes: list`, `dates: list` | — | 144 |
| `price_arrays` | 함수 | `(prices: DataFrame, *, cache: bool=True)` → `PriceArrays` | `close`/`trade_value` 열 누락 `KeyError` | 158 |

`__all__`(30–43행)은 위 12개와 같다.

비공개 헬퍼: `_panel_cache_key(prices, value)`(94–99행) — `(value, (n행, 3), sha1(hash_pandas_object(prices[[code, date, value]], index=False)))`.

## 3. 데이터 흐름

### 입력

- `prices`: 긴 `code`/`date`/`close`/`trade_value`(백만원). 종가는 키움 부호 종가일 수 있다. `date`·`code` 의 타입은 무엇이든 되지만, 이 라벨이 그대로 패널 축이 된다.
- `earnings_panel`: `features.fundamentals.earnings_yoy_panel` 출력(`code`, `date` 문자열, `yoy`, `age_days`).
- `signal_panel`: 긴 `code`/`date`/`signal`.

### 처리

1. `panel_pivot`(정본 `:23`): `pivot_table(index=code, columns=date, values=value, aggfunc="first").abs()`. 같은 (code, date) 가 여러 행이면 **첫 비결측 값**을 쓴다. `pivot_table` 은 값이 전부 NaN 인 열을 기본으로 버린다(`dropna=True`).
2. `price_arrays`(158–179행): `close` 와 `trade_value` 를 피벗한다(캐시 경유가 기본). 축(`codes`, `dates`)은 **`close` 피벗**의 행·열이다(175–176행). `V` 는 그 축으로 재인덱스한다(178행). 둘 다 `.copy()` 로 소유권을 갖는다(177–178행). 날짜 이동은 없다.
3. `yoy_panels`(54–67행): `yoy`(와 있으면 `age_days`)를 같은 방식으로 피벗해 `(codes, dates)` 로 재인덱스한다. `age_days` 열이 없으면 전부 NaN.
4. `resolve_signal`(70–82행): `signal_panel` 이 있으면 그것을 피벗하고 `age` 는 전부 NaN, 없으면 `yoy_panels`.
5. `ffill_axis1`(46–51행): 각 행에서 마지막 유효 열 인덱스를 `maximum.accumulate` 로 전파해 그 값을 가져온다. 앞머리 NaN 은 열 0 을 가리키는데 그 값이 NaN 이라 그대로 남는다.
6. `PanelCache.panel_pivot`(115–126행): 키를 만들고 있으면 LRU 갱신 후 같은 객체를 반환, 없으면 피벗·저장·초과 시 가장 오래된 항목 제거.

### 출력

- numpy 패널(행 = `codes`, 열 = `dates`, float64), 축 리스트, DataFrame 피벗. 부수효과: 모듈 전역 `PANEL_CACHE` 상태(항목·적중 수).

### 흐름도

```
prices(code,date,close,trade_value)
   ──_panel_cache_key(sha1)──▶ PANEL_CACHE(LRU 4) ──miss──▶ panel_pivot(abs, first)
   ──price_arrays──▶ C (close 축) , V = trade_value.reindex(close 축) , codes, dates   [둘 다 copy]
earnings_panel(code,date,yoy,age_days) ──yoy_panels / resolve_signal──▶ sig, age  (codes×dates, 이동 없음)
signal_panel(code,date,signal) ──resolve_signal──▶ sig, age=NaN
C ──ffill_axis1──▶ 날짜 방향 앞 채움 (book.context, validation.ic)
```

## 4. 의존 관계

- import: `hashlib`, `collections.OrderedDict`, `dataclasses.dataclass`, `numpy`, `pandas`, `krx_quant_core.backtest.panels`(`adv_panel`, `forward_returns`, `lookup_panel`, `panel_pivot`).
- 사용처(grep):
  - `price_arrays`: `src/swing_it/strategies/pead.py:102,147,191,247`, `src/swing_it/strategies/lowvol.py:95,124,167`, `src/swing_it/engine/recipe.py:58`, `research/experiments/pead_refinement.py:44`(총 11줄)
  - `resolve_signal`: `src/swing_it/strategies/pead.py:104,149,193`, `src/swing_it/engine/recipe.py:60`, `tests/test_parity_pead.py:18`, `tests/test_engine_recipe.py:13`(총 13줄)
  - `ffill_axis1`: `src/swing_it/book/context.py:12,39`, `src/swing_it/validation/ic.py:15,36`, `tests/test_book_units.py:25,224`
  - `panel_pivot`: 36줄. 예 `research/experiments/prop_feasibility.py:45`, `research/experiments/inst_flow_accel_gate.py:31`, `research/signals/contrarian_retail.py:199,470`, `tests/test_parity_pead.py:45-46`
  - `lookup_panel`: `src/swing_it/strategies/lowvol.py:100,102,128`, `tests/test_engine_panels.py:58`
  - `adv_panel`: `tests/test_engine_panels.py:72`(`src/swing_it/features/universe.py:48` 의 `adv_panel` 은 같은 이름의 **인자**다)
  - `PanelCache`: `tests/test_engine_panels.py:108,124`. `PANEL_CACHE`·`cached_panel_pivot`·`forward_returns`·`PriceArrays` 를 엔진 밖에서 직접 쓰는 곳은 없다.

## 5. 함수별 심층 리뷰

### `ffill_axis1` (46–51행)

- `idx = where(~isnan(C), arange(n_cols), 0)` 후 `maximum.accumulate(axis=1)` 은 각 칸에서 "지금까지의 마지막 유효 열"을 준다. 팬시 인덱싱 `C[rows[:, None], idx]` 로 새 배열을 만든다(원본 불변).
- 앞머리 NaN 은 idx 0 을 가리키는데 `C[:, 0]` 이 NaN 이므로 NaN 으로 남는다. 열 0 이 유효하면 그 뒤 NaN 은 열 0 값으로 채워진다. 정상 동작이다.
- docstring 은 core `_ffill_axis1_nb` 와 비트까지 같다고 적는다. 설치본 0.7.0 에서 그 함수를 확인하지 않았다(확인 필요). `tests/test_book_units.py:224` 가 기대 배열과의 동일성을 시험한다.
- 상장폐지 뒤의 NaN 도 마지막 종가로 끝없이 채운다. 호출자(`book/context.py:39` 의 `Cff`)가 폐지 청산가 용도로 쓰는 것이 의도다.

### `yoy_panels` (54–67행)

- 날짜 이동이 없다. t 열의 값은 `earnings_yoy_panel` 이 정한 "t 에 알려진 값"(`avail_date ≤ t`, `src/swing_it/features/fundamentals.py:50-53`)이다. 그 값을 언제 거래에 쓰는지는 시뮬레이터의 진입 규약(`rank_tilt` t+1, `staggered` t)이 정한다. 이 분리 때문에 같은 패널이 두 시뮬레이터에서 서로 다른 룩어헤드 성질을 갖는다(`sim_crosssectional.py.md` #2).
- **라벨 일치 재인덱스.** `earnings_panel.date` 는 문자열 `YYYY-MM-DD` 다(`src/swing_it/features/fundamentals.py:132`, `:151`, `:186`). `dates` 가 `datetime.date`·`Timestamp` 면 하나도 맞지 않아 패널 전체가 NaN 이 된다. 예외가 나지 않고 시뮬레이터는 빈 `periods` 를 돌려준다. `code` 도 같다(정수 vs 6자리 문자열). 발견 #1.
- `aggfunc="first"` 라 같은 (code, date) 에 값이 여럿이면 첫 비결측을 쓴다. `earnings_yoy_panel` 은 (code, date) 당 한 행이라 실제로는 문제없다.

### `resolve_signal` (70–82행)

`signal_panel` 경로에서는 `age` 가 전부 NaN 이므로 `fresh_days>0` 을 함께 주면 `age ≤ fresh_days` 가 모두 거짓이 되어 **모든 신호가 사라진다**(`krx_quant_core/backtest/crosssectional.py:87-88`). docstring 은 "freshness only applies to the raw YoY path"라고만 적는다. 결과는 빈 periods 이고 예외가 없다. 발견 #2.

### `_panel_cache_key` (94–99행)

`hash_pandas_object(sub, index=False)` 는 행마다 64비트 해시를 내고, 그 바이트열 전체를 sha1 한다. 행 순서가 다르면 키가 달라진다(피벗 결과는 같은데 캐시 미스). 열 이름 `value` 와 shape 도 키에 들어간다. 호출마다 전체 행을 해시하므로 O(N) 비용이 매번 든다. 수백만 행이면 피벗보다는 싸지만 무시할 정도는 아니다.

### `PanelCache` (102–131행)

- 적중 시 **같은 DataFrame 객체**를 돌려준다(120행). 받은 쪽이 그 프레임을 제자리에서 고치면 캐시가 오염된다. `price_arrays` 는 `.copy()` 로 방어한다(177–178행). `cached_panel_pivot` 을 직접 쓰는 호출자는 지금 없다. 설치본 pandas 3.0.5 는 Copy-on-Write 가 기본이라 `to_numpy()` 결과가 읽기 전용 뷰가 되는 경우가 많아 위험이 줄었다.
- 기본 `maxsize=4` 의 근거가 105–108행에 있다. 전 종목 피벗 하나가 약 50MB 라 상한이 곧 상주 메모리 상한이다.
- 스레드 안전하지 않다(`OrderedDict` 조작에 잠금 없음). 다중 프로세스 작업자는 각자 캐시를 가지므로 문제없다.

### `cached_panel_pivot` (139–141행)

모듈 전역 캐시로 위임한다.

### `PriceArrays` (144–155행)

frozen dataclass 지만 필드인 numpy 배열은 가변이다. "frozen"은 필드 재할당만 막는다.

### `price_arrays` (158–179행)

- 축은 `close` 피벗에서 가져온다. `trade_value` 에만 있는 (code, date)는 버려지고, `close` 에만 있는 칸의 `V` 는 NaN 이다.
- `close` 값이 전부 NaN 인 날짜 열은 `pivot_table` 이 버린다. 그 날은 `dates` 에 없으므로 시뮬레이터의 "t+1"·"t+horizon" 은 **패널 열 기준**이다. 전 종목이 결측인 날이 데이터에 있다면 거래일 수가 그만큼 줄어든다.
- `cache=True` 가 기본이라 프레임 해시 비용이 매 호출 든다.
- 두 배열을 모두 복사하는 이유를 docstring(166–170행)이 설명한다. 맞는 방어다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/engine/panels.py:57-58`, `:77-79` | 신호 패널을 가격 축으로 재인덱스할 때 라벨 타입이 다르면(문자열 날짜 vs `datetime.date`, 6자리 문자열 코드 vs 정수) 신호가 전부 NaN 이 되고 시뮬레이터가 빈 결과를 예외 없이 돌려준다. 현 호출자는 `astype(str)` 로 맞춘다. | 재인덱스 뒤 유효 칸이 0 이면 `ValueError` 를 내거나, `price_arrays` 와 `resolve_signal` 에서 키를 문자열로 정규화한다. |
| 2 | Low | `src/swing_it/engine/panels.py:76-81` | `signal_panel` 경로의 `age` 는 전부 NaN 이라 `fresh_days>0` 과 함께 쓰면 모든 신호가 조용히 사라진다. | `signal_panel` 이 있고 `fresh_days>0` 이면 오류를 내도록 호출 경로(래퍼·recipe)에서 검사한다. |
| 3 | Info | `src/swing_it/engine/panels.py:115-120` | 캐시 적중 시 같은 DataFrame 객체를 공유한다. `price_arrays` 는 복사로 방어하지만 `cached_panel_pivot` 직접 호출자는 보호받지 못한다(현재 직접 호출자 없음). | docstring 에 "반환 프레임을 수정하지 말 것"을 적는다. |
| 4 | Info | `src/swing_it/engine/panels.py:94-99` | 캐시 키가 행 순서에 민감하고 매 호출 전체 해시(O(N))를 계산한다. | 그대로 두어도 된다. 성능 문제가 보이면 프레임 `id` + 버전 키로 바꾼다. |

## 7. 테스트 커버리지

`tests/test_engine_panels.py`(129줄, 7개):
- `test_panel_pivot_abs_shape_and_matches_source`(45): abs·모양, `pead._panel` 별칭과 일치.
- `test_lookup_panel_reindexes_and_matches_source`(54), `test_adv_panel_trailing_mean_and_matches_source`(70).
- `test_yoy_panels_shape_and_age_fallback`(80): `age_days` 없으면 NaN.
- `test_resolve_signal_prefers_precomputed_panel`(92): 선계산 신호 우선, `age` NaN.
- `test_panel_cache_hit_and_miss`(107), `test_panel_cache_evicts_least_recently_used`(123): 적중·미스·LRU 제거·`clear`.

`tests/test_book_units.py:224` 가 `ffill_axis1` 을 기대 배열과 비교한다.

덮지 않는 경로: `price_arrays` 직접 테스트(복사 소유권, 축 출처), 키 타입 불일치(#1), `signal_panel` + `fresh_days`(#2), 행 순서만 다른 프레임의 캐시 미스.
