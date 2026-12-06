# `src/swing_it/book/riskmodel.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 129줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

PIPELINE 6단계 위험모델 빌드 경로다. 모듈 docstring(1~5행): "원천 대조(이음매)·패널·격자별 모델과 입력 해시 캐시. core 위험모델 층은 부를 때 import 한다."

- 숫자는 core `build_risk_model` 이 만든다. 여기는 PEAD 단계 B 가 그 함수에 넘긴 입력을 만드는 경로를 옮긴 것이다. 옮기기 전 캐시 모델과 비트 동일함을 실데이터로 확인했다(`research/logs/pead_optimizer/B_modules_parity.json`, 4~5행).
- 네 단계로 나뉜다.
  1. `load_guarded`: core `load_risk_inputs` 결과에 `seam.seam_guard` 를 건다.
  2. `build_panels`: 스타일 원값 → 시총 가중 표준화 노출, 업종이 처음 나오는 날부터 자른 패널 묶음.
  3. `build_models`: 격자일마다 `t → (행 번호, X, F, D, 팩터 이름)` 일 단위 모델을 포크 풀로 만들고, 입력 해시가 붙은 파일에 캐시한다.
  4. `as_risk_model`: 튜플을 core `RiskModel` 객체로 되돌린다.
- 캐시 설계의 이유(`build_models` docstring 109행): 옛 구현은 경로가 있으면 설정을 보지 않고 읽어, 다른 `shrink` 로 불러도 옛 모델을 돌려줬다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `SECONDARY_MIN_ABS_RET` | 상수 | `0.3` (PO-3.3) | — | 25 |
| `MIN_EXPOSURE_NAMES` | 상수 | `30` | — | 26 |
| `load_guarded` | 함수 | `(con, x0: RiskInputs, end: str, *, secondary_min_abs_ret: float = 0.3)` → `(x: RiskInputs, seam: ndarray[bool], info: dict)` | DB·`read_seam_sources` 예외(`AssertionError`: end 뒤 날짜) | 31 |
| `exposures` | 함수 | `(x: RiskInputs, raw: dict[str, ndarray N×T], mask: ndarray[bool] N×T)` → `dict[str, ndarray N×T]` | `CoreLayerMissing` | 38 |
| `build_panels` | 함수 | `(x: RiskInputs)` → `dict{R, cap, msk, lab, Xs, dates, first, raw}` | `CoreLayerMissing` | 55 |
| `model_key` | 함수 | `(c: dict, need: Iterable[int], *, vra: float \| None = None, shrink: float = 0.3)` → `str`(16 hex) | — | 80 |
| `build_models` | 함수 | `(c: dict, need, workers: int, path: Path, log: Callable[[str], None], *, vra=None, shrink: float = 0.3)` → `dict[int, tuple]` | 피클 읽기 예외, core 예외 | 106 |
| `as_risk_model` | 함수 | `(models: dict, t: int)` → `(RiskModel, idx)` | `KeyError`, `CoreLayerMissing` | 126 |

비공개:
- `_CTX`(28행): 작업자 전역.
- `_hash_array(h, arr)`(69~77행): 모양·dtype·바이트를 해시에 넣는다. object 배열은 `factorize` 로 코드+고유값 문자열로 바꾼다.
- `_set_ctx(job)`(92~95행): 풀 `initializer`.
- `_build(a)`(98~103행): 작업자에서 `build_risk_model(..., asof_index=a, codes=arange(N))` 을 부른다.

## 3. 데이터 흐름

- 입력
  - DB(읽기 전용): `storage.read_seam_sources` 가 `daily_bars_raw.close`, `supply_demand.close`(절댓값), `corporate_actions(code, date)` 를 `[dates[0], end]` 로 읽는다.
  - core `load_risk_inputs` 결과 `x0`: `codes`, `dates`, `ret`, `close`, `cap`, `sector`(object), 스타일 원값 재료. core 는 `ret[:, 1:] = close[:, 1:]/close[:, :-1] − 1` 로 수익을 만든다.
- 처리
  1. `load_guarded`(31~35): 원천 읽기 → `seam_guard(..., secondary_min_abs_ret)` → `dataclasses.replace(x0, ret=rf, close=cf)`. 이음매 셀이 NaN 인 수익과 이음매를 걷어낸 종가가 나간다.
  2. `build_panels`(55~66): `has_sec = sector != None`(59). `mask = has_sec ∧ cap 유한 ∧ cap > 0 ∧ close 유한`(60). core `style_panels(x)` 로 원값(61) → `exposures`(62) → `first = 업종이 처음 나오는 열`(63) → `[:, first:]` 로 자른 묶음(64~66).
  3. `exposures`(38~52): 스타일마다, 날짜마다 유효 종목이 30 개 미만이면 NaN 열(46~47). 아니면 core `standardize(v[:, t], cap[:, t], m)`(시총 가중 표준화)(48), 유효 종목의 비유한 노출은 0(49).
  4. `model_key`(80~89): `need`(정렬)·`vra`·`shrink` JSON + `R`·`cap`·`msk`·`lab`·스타일 노출 전부의 해시 → 16 hex.
  5. `build_models`(106~123): 경로 `<stem>_in<키><suffix>` 가 있으면 피클을 읽어 돌려준다(113~116). 없으면 포크 풀로 `need` 의 격자일마다 `_build` → 사전 → 피클 쓰기 → 로그(117~122).
  6. `_build`(98~103): core `build_risk_model(R, Xs, lab, cap, msk, a, codes=arange(N), spec_shrink, spec_vra_half_life)`. core docstring 에 따르면 입력을 `[:, :a+1]` 로 먼저 잘라 a 열까지만 쓴다. 노출 X 는 a 열 값이다. 반환 모델의 종목은 a 에 유효한 것만이다. `codes` 를 행 번호로 주므로 모델 좌표가 곧 (잘린) 패널 행 번호다.
- 출력: 모델 사전, 캐시 파일(부수효과), 로그 한 줄.

```
DB: daily_bars_raw, supply_demand, corporate_actions ─> read_seam_sources
core load_risk_inputs ─> x0 ─────────────┐
                                         v
                  load_guarded: seam_guard ─> x (ret NaN at seam, close 보정)
                                         │
                                         v
 build_panels: mask = 업종 ∧ cap>0 ∧ close 유한, style_panels → exposures(시총가중 표준화, 30개 미만 NaN)
               [:, first:] 로 자름 ─> c = {R, cap, msk, lab, Xs, dates, first, raw}
                                         │
                                         v
 build_models(c, need): key = sha256(need, vra, shrink, R, cap, msk, lab, Xs)[:16]
        캐시 있음 ─> pickle.load
        없음 ─> fork_pool(_set_ctx) ─> _build(a) = core build_risk_model(asof=a) ─> {a: (idx, X, F, D, names)} ─> pickle.dump
                                         │
                                         v
                         Ctx.models (a 는 잘린 패널 열 번호)
```

## 4. 의존 관계

- import: `dataclasses`, `hashlib`, `json`, `pickle`, `pathlib.Path`, `typing`, `numpy`, `pandas`, `swing_it.book.seam.seam_guard`, `swing_it.book.pool.fork_pool`, `swing_it.core_layers.core_layer`(→ `krx_quant_core.risk.factor_model`의 `standardize`·`build_risk_model`·`RiskModel`, `krx_quant_core.data.risk_inputs.style_panels`), `swing_it.storage.read_seam_sources`.
- 쓰는 곳(grep, 실제 import 5곳):
  - `research/experiments/pead_optimizer_po3.py:54` — `build_models` 래퍼(76~78행).
  - `research/experiments/pead_optimizer_po4.py:60` — `build_panels`, `load_guarded`.
  - `research/experiments/pead_optimizer_c0.py:41` — `exposures`.
  - `tests/test_pead_optimizer_riskmodel.py:17`, `tests/test_book_units.py:511`.
  - 간접: `research/experiments/pead_optimizer_b.py:265` 가 `P3.build_models(c, grid, …)` 로 부른다.

## 5. 함수별 심층 리뷰

### `load_guarded(con, x0, end, *, secondary_min_abs_ret)` (31~35행)

- 기본값이 0.3(PO-3.3)이다. `seam_guard` 의 기본값 `None`(PO-2)과 다르다. 6단계 러너는 이 함수를 통해 PO-3.3 동작을 받는다.
- `end` 는 원천 읽기 상한이다. `read_seam_sources` 는 end 뒤 날짜가 섞이면 `AssertionError` 를 던진다(`storage.py:524-525`). 2026-09-14 애프터마켓 오염 날짜 가드는 없다(대조 전용이라는 docstring, `storage.py:505-507`).

### `exposures(x, raw, mask)` (38~52행)

- 날짜·스타일마다 파이썬 루프로 core `standardize` 를 부른다. T≈1,500, 스타일 수 K 면 1,500·K 번이다. 정확성 문제는 아니다.
- 유효 종목의 비유한 노출을 0(시총 가중 평균)으로 둔다(49). 노출을 모르는 종목을 평균 노출로 본다는 가정이다. 그 종목의 스타일 위험은 과소 추정될 수 있다.
- 시총은 같은 날 `x.cap[:, t]` 다. 레포 CLAUDE.md 의 "시총 = 원 종가 × 그 시점 주식수(as-of)"를 core 로더가 지키는지는 core 몫이다.

### `build_panels(x)` (55~66행)

- `has_sec = np.not_equal(sector, None)`(59). 주석이 밝히듯 NaN 은 None 이 아니므로 업종 있음으로 센다. 업종 패널의 결측이 None 이 아니라 NaN(float)으로 들어오면, 업종 없는 종목이 마스크에 들어가고 `lab` 에 NaN 라벨이 생긴다. 그 라벨은 core 에서 하나의 업종 더미가 되거나(확인 필요), 북의 업종 편차 계산에서 보이지 않는다(`accounting.py:69-70`). 옛 구현과 같게 둔 것이라 B 재현에는 맞다.
- `first = argmax(has_sec.any(axis=0))`(63). 업종이 하나도 없으면 argmax 가 0 을 돌려 자르지 않는다. 그 경우 모든 열이 업종 없음이라 마스크가 비어 core 에서 실패할 것이다.
- **좌표 계약**: 반환 패널은 `first` 부터 자른 좌표다. `build_models` 의 `need`(격자일)와 북의 `Ctx`(열 번호)도 같은 잘린 좌표여야 한다. B 러너는 `sl = slice(first, None)` 으로 다른 패널을 함께 자른다(`pead_optimizer_b.py:283`, `pead_optimizer_po3.py:356-360`). 이 계약을 확인하는 코드는 이 모듈에 없다. 다른 좌표의 `need` 를 넘기면 `first` 만큼 날짜가 밀린 모델이 조용히 만들어진다.
- `raw`(자르지 않은 스타일 원값)도 함께 돌려준다. 호출자가 `a + first` 로 원래 좌표를 읽는다(`pead_optimizer_po3.py:202`).

### `_hash_array(h, arr)` / `model_key(c, need, *, vra, shrink)` (69~89행)

- 모양·dtype·바이트를 모두 넣는다. object 배열(업종 라벨)은 `factorize(use_na_sentinel=True)` 로 코드와 고유값 문자열을 넣는다. None 과 NaN 이 모두 결측 표지(−1)로 같아진다. 둘이 다른 의미라도 키는 같다(값이 같은 모델을 만드는지는 core 처리에 달렸다).
- 해시에 들어가지 않는 것: `dates`(날짜 표시), core 코드 판, `cov_half_life`·`spec_half_life`·`nw_lags`·`n_groups`(core 기본값). docstring(110행)이 core 판 변경은 경로 이름에 적으라고 한다(`pead_optimizer_b.model_cache_name`). core 기본 반감기가 바뀌면 같은 키로 옛 모델을 읽는다. 경로에 core 판을 적는 규약이 이를 막는다.
- 키는 sha256 앞 16 hex(64 비트)다. 충돌 위험은 무시할 만하다.

### `_build(a)` (98~103행)

- 작업자 전역 `_CTX` 를 읽는다. 부모에서 부르면 `_CTX` 가 빈 사전이라 `KeyError` 다.
- 반환 `m.codes.astype(int)` — 행 번호다. `risk.sub_model` 이 정수 dtype 을 요구한다(`risk.py:28-30`).
- 미래 정보: core 가 `[:, :a+1]` 로 먼저 자른다(core docstring). 노출 `Xs` 는 `build_panels` 가 전체 기간으로 계산하지만 날짜별 횡단면 표준화라 a 열 노출에 a 뒤 정보가 들어가지 않는다. 스타일 원값 자체가 a 열에서 미래 정보를 쓰지 않는지는 core `style_panels` 몫이다.

### `build_models(c, need, workers, path, log, *, vra, shrink)` (106~123행)

- 캐시 읽기(114~116): `pickle.load` 는 임의 코드를 실행할 수 있다. 로컬에서 만든 파일만 읽는 전제다.
- 캐시 쓰기(120~121): 결과 파일에 바로 쓴다. 쓰는 도중 중단되면(OOM·Ctrl-C) 잘린 피클이 키 경로에 남는다. 다음 실행은 `keyed.exists()` 가 참이라 그 파일을 읽다 `EOFError`/`UnpicklingError` 로 멈춘다. 조용히 틀리지는 않지만 사람이 지워야 한다.
- 작업자 수: `fork_pool` 이 `OMP_NUM_THREADS` 없으면 경고한다. core 위험모델은 numpy 선형대수를 쓰므로 스레드 경합 위험이 실제로 있다(레포 CLAUDE.md "실행 환경 함정").
- `imap_unordered(chunksize=2)` 결과를 사전으로 모으므로 순서는 상관없다.

### `as_risk_model(models, t)` (126~129행)

- 튜플을 core `RiskModel(codes=idx, names, X, F, D)` 로 되돌리고 `idx` 를 함께 준다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/riskmodel.py:120-121` | 캐시 피클을 최종 경로에 바로 쓴다. 중단되면 잘린 파일이 키 경로에 남아 다음 실행이 읽기 예외로 멈춘다. | 임시 파일에 쓴 뒤 `os.replace` 로 옮긴다. |
| 2 | Low | `src/swing_it/book/riskmodel.py:59-60` | `has_sec` 가 None 만 업종 없음으로 본다. 업종 결측이 NaN 으로 들어오면 업종 없는 종목이 마스크에 들어가고 NaN 라벨이 생긴다(확인 필요: core `load_risk_inputs` 의 sector 결측 표현). 옛 구현과 같게 둔 것이다. | 새 연구 경로에서는 `pd.notna(sector) & (sector != None)` 로 판정하고 B 재현은 옛 동작을 유지한다. |
| 3 | Low | `src/swing_it/book/riskmodel.py:63-66` | 반환 패널은 `first` 부터 자른 좌표다. `need`·`Ctx` 가 같은 좌표라는 계약을 확인하는 코드가 없다. 다른 좌표를 넘기면 `first` 만큼 날짜가 밀린 모델이 조용히 만들어진다. | `build_models` 가 `c["dates"]` 와 함께 날짜로 된 `need` 를 받거나, 모델 사전에 asof 날짜를 같이 저장해 `Ctx.dates[t]` 와 대조한다. |
| 4 | Info | `src/swing_it/book/riskmodel.py:80-89` | 캐시 키에 core 판·core 기본 반감기가 없다. docstring 이 경로 이름에 core 판을 적는 규약으로 막는다고 밝힌다. | 규약을 지키는 래퍼(`model_cache_name`) 밖에서 `build_models` 를 직접 부르는 새 러너에 같은 규약을 요구한다. |

## 7. 테스트 커버리지

- `tests/test_pead_optimizer_riskmodel.py:32` 캐시 재사용, `:44` 입력이 바뀌면 옛 캐시를 읽지 않음, `:65` 다른 `shrink` 가 실제로 다른 모델, `:72` 무관한 항목은 키에 영향 없음, `:77` `as_risk_model` 좌표 유지, `:86` 옛 이름의 캐시를 읽지 않음.
- `tests/test_book_units.py:509` `test_model_key_changes_with_every_input`.
- `tests/real_db/test_b_json_reproduction.py:168` — 실DB 경로(`load_guarded`·`build_panels`·`build_models`)로 B.json 재현.
- 덮지 않는 것: 잘린 캐시 파일, NaN 업종 라벨, `first` 좌표 불일치, `exposures` 의 30개 미만 날.
