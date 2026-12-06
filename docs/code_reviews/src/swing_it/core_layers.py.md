# `src/swing_it/core_layers.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 27줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

krx-quant-core 의 **미배포 레이어**(위험모델·최적화·충격비용·기여)를 호출 시점에 import 하는 얇은 래퍼다. docstring(`core_layers.py:1-4`):
swing-it 기본 핀(`pyproject.toml:21` `krx-quant-core==0.7.0`)에는 그 레이어가 없어서, 모듈 머리에서 끌어오면 그 핀에서 import 부터 죽는다.
그래서 `book/` 모듈들은 머리에서 이 함수만 import 하고, 레이어는 실제로 쓸 때 부른다. 없으면 "무엇을 해야 하는지" 담은 `CoreLayerMissing` 을 낸다.

`tests/test_pipeline_checks.py:223-226`(`test_book_modules_import_on_the_default_pin`)이 이 설계의 목적 — 기본 핀에서도 `swing_it.book.*` 가 import 된다 — 을 고정한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `CoreLayerMissing` | 클래스(`ImportError` 하위) | — | — | 12 |
| `core_layer` | 함수 | `(module: str) → types.ModuleType` | `CoreLayerMissing`(빠진 모듈 이름이 `krx_quant_core` 로 시작), 그 밖의 `ModuleNotFoundError`·`ImportError` 는 그대로 | 16 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

- 입력: 모듈 경로 문자열(예 `"krx_quant_core.costs.impact"`).
- 처리: `importlib.import_module(module)`(`:19`). `ModuleNotFoundError` 이고 `e.name` 이 `krx_quant_core` 로 시작하면 안내 메시지와 함께 `CoreLayerMissing` 으로 바꿔 던진다(`:20-27`, `from e` 로 원인 보존).
  아니면 원래 예외를 다시 던진다(`:21-22` — 레이어 안 다른 의존성, 예 cvxpy, 문제를 가리지 않는다).
- 출력: 모듈 객체. 부수효과는 import 에 따른 `sys.modules` 등록뿐이다. 파일·네트워크·DB 없음.

```
book/costs.py · book/optimized.py · book/riskmodel.py
   └─ core_layer("krx_quant_core.X") ─► importlib.import_module
          ├─ 성공 ─► ModuleType ─► .속성 접근
          ├─ ModuleNotFoundError(name=krx_quant_core*) ─► CoreLayerMissing("…0.7.0 … uv run --with …")
          └─ 그 밖의 오류 ─► 그대로 전파
```

## 4. 의존 관계

- import: `__future__.annotations`, `importlib`, `types.ModuleType`(표준 라이브러리만).
- 호출자(grep `core_layer`):
  - `src/swing_it/book/costs.py:17,49` — `krx_quant_core.costs.impact.trade_cost_bp`.
  - `src/swing_it/book/optimized.py:20,159` — `krx_quant_core.portfolio.optimize`.
  - `src/swing_it/book/riskmodel.py:21,40,57,99,129` — `krx_quant_core.risk.factor_model`(`standardize`, `build_risk_model`, `RiskModel`), `krx_quant_core.data.risk_inputs.style_panels`.
  - `tests/test_pipeline_checks.py:14,238-256`, `tests/test_book_units.py:358`.

## 5. 함수별 심층 리뷰

### `CoreLayerMissing` (`:12-13`)

- `ImportError` 하위라 기존 `except ImportError` 처리와 호환된다. 별도 속성 없음.

### `core_layer` (`:16-27`)

- 불변식: 반환값은 항상 import 된 모듈이다. 비용 레이어가 없을 때 0 비용으로 조용히 진행하지 않는다 — 호출자 쪽 테스트가 이를 고정한다
  (`tests/test_pipeline_checks.py:259-265`, `tests/test_book_units.py:355-362`).
- 경계값:
  - `krx_quant_core` 자체가 없거나 하위 패키지가 없으면 `e.name` 이 `krx_quant_core…` 라 `CoreLayerMissing`.
  - 레이어 모듈은 있는데 그 안에서 다른 `krx_quant_core.*` 하위 모듈을 못 찾는 경우도 `CoreLayerMissing` 이 된다(핀 불일치라 메시지 취지와 맞다).
  - 모듈은 있으나 **속성이 없는 경우**(핀 사이에 이름이 바뀐 함수)는 이 함수를 지나 호출자의 `.standardize` 등에서 `AttributeError` 로 난다. 안내 메시지가 없다(#C1).
  - `from x import y` 실패 같은 `ImportError`(ModuleNotFoundError 아님)는 그대로 전파된다.
  - `e.name` 이 `None` 이면 빈 문자열로 보고 원래 예외를 다시 던진다(`:21`).
- 메시지에 핀 `0.7.0` 이 하드코딩돼 있다(`:24`). `pyproject.toml:21` 핀을 올리면 메시지가 낡는다. 테스트(`tests/test_pipeline_checks.py:244`)가 `0\.7\.0` 을 정규식으로 요구하므로 핀 변경 시 함께 고쳐야 한다(#C2).
- 호출마다 `importlib.import_module` 을 부르지만 두 번째부터는 `sys.modules` 캐시라 비용은 무시할 만하다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| C1 | Low | `src/swing_it/core_layers.py:16-27`; 호출 `src/swing_it/book/riskmodel.py:40,57,99,129` | 모듈은 있고 속성이 없는(핀 간 API 변경) 경우 `AttributeError` 로 나며 "어느 core 커밋이 필요한지" 안내가 없다. | `core_layer(module, attr=None)` 로 속성까지 확인해 같은 안내로 감싼다. |
| C2 | Info | `src/swing_it/core_layers.py:24`; `pyproject.toml:21`; `tests/test_pipeline_checks.py:244` | 기본 핀 버전이 메시지·테스트·pyproject 세 곳에 중복된다. | `importlib.metadata.version("krx-quant-core")` 로 실제 설치 버전을 메시지에 넣는다. |

## 7. 테스트 커버리지

- `tests/test_pipeline_checks.py:238-245` — 레이어 두 개(`portfolio.optimize`, `costs.impact`)가 없을 때 `CoreLayerMissing` 과 `0.7.0 … 미배포` 메시지.
- `tests/test_pipeline_checks.py:248-256` — 다른 의존성(cvxpy) 누락은 `CoreLayerMissing` 으로 바꾸지 않는다.
- `tests/test_pipeline_checks.py:259-265`, `tests/test_book_units.py:355-362` — 비용 레이어 부재가 0 비용이 아니라 오류.
- `tests/test_pipeline_checks.py:223-226` — 기본 핀에서 `book` 모듈 import 가능.
- 덮지 않는 경로: 속성 부재(C1), 실제 레이어가 설치된 환경에서의 성공 경로(기본 핀 CI 에서는 레이어가 없다).
