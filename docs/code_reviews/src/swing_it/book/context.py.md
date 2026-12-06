# `src/swing_it/book/context.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 122줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

북이 읽는 입력 묶음(`Ctx`)과 스텝 하나의 기록(`StepRec`)을 정의한다. 모듈 docstring(1행): "북이 읽는 패널 묶음과 스텝 기록."

- `Ctx` 는 `code × date` 패널 묶음이다. 행은 위험모델 좌표(전체 패널 행 번호), 열은 거래일이다(17행). 금액 단위는 필드 이름에 적었다(`tv_won` 원, `adv` 백만원). `trade_value` 단위 사고(레포 CLAUDE.md "trade_value 단위는 백만원", 4f6ef61)를 이름으로 막으려는 설계다.
- `StepRec` 은 `accounting.simulate` 가 스텝마다 채우는 기록이다. 성과(`gross`·`cost1`·`bench`)와 불변식 재료(`cash`·`min_w`·`max_w`·`sector_dev`…)와 진단(`n_frozen`·`n_buy_limit_up`…)을 함께 담는다.
- `delisted` 는 폐지 판정 하나를 모든 북(R·O·accounting)이 같은 정의로 쓰게 한다(PO-6).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `Ctx` | dataclass | `Ctx(dates: DatetimeIndex, C, tv_won, adv, cap, sig, ret, lab, market, grid: list[int], models: dict, delist_after, Cff=None, hs_bp=None)` | `__post_init__`: 모르는 시장 표기는 core `Market.parse` 예외 | 15 |
| `Ctx.in_u` | 메서드 | `(t: int)` → `ndarray[bool]` 길이 N (U_t, 위험모델 종목) | `models[t]` 없으면 `KeyError` | 46 |
| `Ctx.vol` | 메서드 | `(t: int)` → 읽기 전용 `ndarray[float]` (`trailing_vol(ret, t)`) | — | 51 |
| `models_from_mask` | 함수 | `(mask: ndarray[bool] N×T, grid: list[int])` → `{t: (idx, None, None, None, [])}` | — | 60 |
| `index_mask` | 함수 | `(n: int, idx)` → `ndarray[bool]` 길이 n | 범위 밖 인덱스면 `IndexError` | 65 |
| `delisted` | 함수 | `(ctx: Ctx, f: int)` → `ndarray[bool]` | — | 72 |
| `StepRec` | dataclass | 필수 `k, t, date, gross, cost1, bench, turnover, exante_20, factor_share` + 기본값 있는 필드 34개 | — | 77 |

비공개: 인스턴스 캐시 `Ctx._u`·`Ctx._vol`(43~44행). dataclass 필드가 아니라 `__post_init__` 에서 붙는 속성이다.

### `Ctx` 필드 계약

| 필드 | 모양·dtype | 단위·의미 | 출처(대표) |
|---|---|---|---|
| `dates` | `DatetimeIndex` 길이 T | 거래일 | 로더 |
| `C` | N×T float | 수정 종가, 이음매 가드 뒤(`seam.seam_guard` 의 `close_f`). 거래 없는 날 NaN | `riskmodel.load_guarded` |
| `tv_won` | N×T float | 일 거래대금 **원**. 거래정지 0 또는 NaN | `daily_bars.trade_value × 1e6` |
| `adv` | N×T float | t 제외 20일 평균 거래대금 **백만원** | `costs.trailing_adv` |
| `cap` | N×T float | 시총(원 종가 × as-of 주식수). NaN 은 띠 순위에서 빠짐 | 로더 |
| `sig` | N×T float | 진짜 신호(PEAD 는 YoY). 적격 판정에 쓰인다 | 러너 |
| `ret` | N×T float | 일수익, 이음매 셀 NaN | `load_guarded` |
| `lab` | N×T object | WICS 섹터 라벨(None = 없음) | 로더 |
| `market` | 길이 N object | 시장 표기 | 로더 |
| `grid` | list[int] | 결정일 열 번호(오름차순) | 러너 |
| `models` | dict t → `(idx, X, F, D, names)` | 일 단위 위험모델. `idx` 는 행 번호 | `riskmodel.build_models` 또는 `models_from_mask` |
| `delist_after` | 길이 N int | `delisted_stocks.last_trade_date` 의 열 번호. 폐지 아님 = 큰 수 | 러너 |
| `Cff` | N×T float | `C` 의 가로 앞 채우기 | `__post_init__` |
| `hs_bp` | 길이 N float | 종목별 반스프레드 bp | `__post_init__` |

## 3. 데이터 흐름

- 입력: 러너가 DB(정문 `storage.read_prices` 등)와 `riskmodel` 에서 만든 패널을 넘긴다. 이 모듈은 DB 를 읽지 않는다.
- 처리:
  1. `__post_init__`(37~44): `Cff` 가 없으면 `ffill_axis1(C)`(39). 이 함수는 가로 방향으로 NaN 만 채우고 앞머리 NaN 은 둔다(`engine/panels.py:46-51`). 따라서 폐지 뒤에도 마지막 종가가 끝까지 이어진다. `hs_bp` 가 없으면 `Market.parse(m).value` 로 `HALF_SPREAD_BP` 를 찾는다. KONEX 처럼 표에 없는 시장은 큰 쪽(KOSDAQ 15bp)으로 둔다(42).
  2. `in_u(t)`(46~49): `models[t][0]`(행 번호)을 불리언 마스크로 바꿔 캐시.
  3. `vol(t)`(51~57): `trailing_vol(ret, t)` 를 캐시하고 `writeable=False` 로 잠근다. 널 작업자가 같은 격자일을 수백 번 다시 재지 않게 하려는 것이다(52행).
  4. `delisted(ctx, f)`(72~74): `(delist_after < f) & ~isfinite(C[:, f])`.
- 출력: `Ctx` 는 읽기 전용으로 쓰인다는 전제다(캐시 무효화가 없다). `StepRec` 리스트가 `simulate` 의 반환이다.

```
로더/러너 ─> C(가드 뒤), tv_won(원), adv(백만원), cap, sig, ret, lab, market, grid, models, delist_after
                 │
                 v
           Ctx.__post_init__ ─> Cff = ffill_axis1(C), hs_bp = HALF_SPREAD_BP[Market.parse(m)]
                 │
       ┌─────────┼──────────────┬────────────────┐
       v         v              v                v
   in_u(t)    vol(t)      delisted(ctx,f)   simulate → [StepRec…]
  (models[t]) (trailing_vol) (last_trade<f ∧ C[f] NaN)
```

## 4. 의존 관계

- import: `dataclasses`, `numpy`, `pandas`, `krx_quant_core.market.codes.Market`, `swing_it.book.costs`(`HALF_SPREAD_BP`, `trailing_vol`), `swing_it.engine.panels.ffill_axis1`.
- 쓰는 곳(grep, 실제 import 12곳):
  - 북 내부: `accounting.py:9`, `rank.py:7`, `optimized.py:17`, `metrics.py:11`, `nulls.py:14`, `parity.py:12`
  - `examples/pipeline_rank_book.py:21` (`Ctx`, `models_from_mask`)
  - `research/experiments/pead_optimizer_b.py:43` (`Ctx`, `StepRec`, `delisted`)
  - `tests/book_fixtures.py:11`, `tests/test_book_units.py:18`, `tests/test_book_accounting_hand.py:17`

## 5. 함수별 심층 리뷰

### `Ctx` (15~57행)

- `__post_init__` 시장 표기: `Market.parse` 가 한글·소문자를 풀고 모르는 값은 예외를 던진다. 예전에는 모든 종목을 KOSDAQ 으로 매기는 실수가 있었고, 이를 막는 시험이 있다(`tests/test_book_units.py:662,669`).
- 캐시 불변식: `_u`·`_vol` 은 `models`·`ret` 가 바뀌지 않는다는 전제다. `Cff` 도 생성 때 한 번만 계산된다. `C` 를 고친 뒤 `Cff` 를 다시 만들지 않으면 `Cff` 는 옛 값이다. 시험이 이 점을 알고 손으로 다시 만든다(`tests/test_book_units.py:313-317` 의 `ctx.Cff = ffill_axis1(ctx.C)`). 운영 코드는 `Ctx` 를 만든 뒤 고치지 않는다.
- 데이터 함정 관련:
  - 2026-09-14 이후 일봉 종가·거래량에는 애프터마켓 체결이 섞였다(레포 CLAUDE.md). `Ctx` 는 날짜를 검사하지 않는다. 방어는 로더 몫이다. `storage.read_prices` 는 그 날짜 이후를 `CheckError` 로 거부한다(`storage.py:479`).
  - `tv_won` 은 원 단위다. `accounting.py:148` 은 `tv_won > 0` 만 보므로 단위 실수가 나도 거래 가능 판정은 바뀌지 않는다. ADV 는 `adv`(백만원)를 따로 받으니, `adv` 를 원으로 넣으면 `adv_floor`(백만원) 비교가 1e6 배 어긋난다. 이를 막는 검사는 없다. `costs.trade_costs` 로 가는 `adv × 1e6` 가 core 가드(≥1e6 원)를 지나면서 일부만 걸린다.
- `in_u(t)`: `models` 에 t 가 없으면 `KeyError`. `simulate` 는 격자일만 부른다.
- `vol(t)`: 반환 배열을 잠가 호출자가 실수로 덮어쓰지 못하게 한다. `simulate` 는 `np.where(costable, vol, 0.0)` 로 새 배열을 만든다(`accounting.py:178`).

### `models_from_mask(mask, grid)` (60~62행)

- 위험모델 없는 R 북용. `X` 자리가 `None` 이라 `_r_exante` 는 사전 위험 칸을 NaN 으로 둔다(`accounting.py:32`). O 북은 이 모델로 돌 수 없다(`sub_model` 이 `None` 행렬을 인덱싱하다 실패한다).

### `index_mask(n, idx)` (65~69행)

- `np.asarray(idx, dtype=int)` 로 바꾼다. 빈 리스트도 된다. 음수 인덱스는 뒤에서부터 세어 조용히 다른 행을 켠다. 호출자는 모두 `flatnonzero`·`union1d` 결과(음 아님)를 넘긴다.

### `delisted(ctx, f)` (72~74행)

- 정의: `last_trade_date` 가 f 전이고, f 에 가격이 없다. 두 번째 조건은 "코드 재사용 방어"다(73행 docstring). 같은 코드가 새 종목으로 다시 상장해 f 에 가격이 있으면 폐지로 보지 않는다.
- 경계:
  - `delist_after == f−1`(f 전날 마지막 거래) → f 에 가격이 없으면 폐지다. 맞다.
  - 폐지 예정 종목이 f 당일 정리매매로 아직 가격이 있으면(`delist_after ≥ f`) 폐지가 아니다. 거래 가능 종목으로 남는다.
  - 코드 재사용의 반대 방향 위험: 옛 종목을 보유한 채로 폐지일과 새 상장일 사이에 체결일이 한 번도 없으면, 보유가 `Cff` 앞 채우기를 거쳐 새 종목 가격으로 이어진다. 폐지와 재상장 간격이 20거래일보다 짧아야 생기는 일이라 드물다. 확인 필요.
  - 거래정지(`delist_after` 큰 수, `C` NaN)는 폐지가 아니다. `simulate` 에서 얼린 보유가 된다.

### `StepRec` (77~122행)

- 필드 단위: `gross` 는 체결 뒤 NAV=1 기준 스텝 수익(비용 전), `cost1` 은 체결일 비용(1배, NAV 대비), `turnover` 는 Σ|Δw|(매수+매도), `cash` 는 체결 뒤 현금 비중, `delist_mass` 는 폐지 현금화 비중(비용은 있고 회전에는 안 든다).
- `contrib`(102행): `(종목 행, 체결 뒤 비중, 종목 수익, 1배 비용)` 튜플 목록. `metrics.holding_intervals` 와 `check_invariants` 의 Σw 검사가 이 목록을 다시 쓴다. 그래서 `contrib` 는 진단이 아니라 회계 원장의 일부다.
- 기본값 NaN 필드(`sector_dev`, `turn_bound`, `max_part`, `u_excl`…)는 "해당 없음"을 뜻한다. `check_invariants` 는 `np.isfinite(...)` 로 이 필드를 건너뛴다(`accounting.py:248,250,254`). O 북에서 이 값이 NaN 이 되는 버그가 있으면 검사도 함께 건너뛴다. 이 위험은 `tests/test_book_accounting_hand.py:90` 이 일부 덮는다.
- `status` 기본값이 `"optimal"` 이다. R 북 기록도 `optimal` 로 남는다. `book_summary` 의 `optimal_share` 가 R 에서 1.0 으로 찍히는 이유다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/context.py:38-44` | `Cff`·`_u`·`_vol` 이 생성 때 한 번 계산되고 무효화되지 않는다. `C`·`ret`·`models` 를 고친 뒤 재사용하면 옛 값으로 계산한다. 시험은 이를 알고 손으로 다시 만든다(`tests/test_book_units.py:317`). | `Ctx` 를 frozen 으로 바꾸거나, 패널을 `writeable=False` 로 잠근다. |
| 2 | Low | `src/swing_it/book/context.py:72-74` | 코드 재사용 방어가 한 방향만 막는다. 폐지와 재상장 사이에 체결일이 없으면 옛 보유가 `Cff` 를 거쳐 새 종목 가격으로 이어진다(확인 필요: 실데이터에 20거래일 안 재사용이 있는지). | `delist_after < f` 이면서 직전 체결 이후 `C` 에 NaN 구간이 있었던 보유는 폐지로 본다. |
| 3 | Info | `src/swing_it/book/context.py:24-25` | `tv_won`(원)과 `adv`(백만원)는 이름만으로 단위를 지킨다. `adv` 를 원으로 넣어도 막는 검사가 없다(`adv_floor` 비교가 1e6 배 어긋난다). | `__post_init__` 에서 `nanmedian(adv) / nanmedian(tv_won) ≈ 1e-6` 을 확인한다. |
| 4 | Info | `src/swing_it/book/context.py:88` | `StepRec.status` 기본값 `"optimal"` 때문에 R 북의 `optimal_share` 가 1.0 으로 보고된다. | R 은 `status="n/a"` 로 두거나 요약에서 R 의 이 칸을 뺀다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:426` `test_ctx_vol_is_the_trailing_vol_and_read_only` — 캐시 값과 읽기 전용.
- `tests/test_book_units.py:662,669` — 시장 표기 파싱과 모르는 시장 거부.
- `tests/test_book_units.py:307` `test_delisted_holding_goes_to_cash_at_its_last_close` — `delisted` 가 `simulate` 에서 현금화로 이어지는지.
- `tests/test_book_units.py:343` `test_rank_book_runs_without_a_risk_model` — `models_from_mask` 경로.
- 덮지 않는 것: 코드 재사용(폐지 뒤 같은 코드 재상장), 캐시 무효화, 단위 혼동.
