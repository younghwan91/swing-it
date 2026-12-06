# `src/swing_it/validation/keys.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 14줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

이름(문자열)과 정수 키로 난수 생성기를 정한다. 독스트링(1줄): "대상·시나리오 이름으로 정하는 난수 — 실행 순서·작업자 수와 상관없이 같은
값이 나온다." PEAD 최적화 사전등록 PO-1.7 의 시드 규약이다(13줄). 병렬 작업자에게 일을 나눠도, 호출 순서를 바꿔도 같은 널·부트스트랩 표본이
나오게 하는 것이 목적이다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `SEED` | 상수 `int` | `20261101` | — | 9 |
| `keyed_rng` | 함수 | `(name: str, *extra: int, seed: int = SEED) → np.random.Generator` | `TypeError`(정수가 아닌 `extra`), `ValueError`(음수 `extra`, SeedSequence 검사) | 12 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

- 입력: 이름 문자열, 추가 정수 키(예: 순열 번호 `r`), 기본 시드.
- 처리(14줄): `SeedSequence(seed, spawn_key=(crc32(name.encode()), *extra))` 로 `default_rng`(PCG64)를 만든다.
- 출력: 독립 `np.random.Generator`. 부수효과 없음(전역 난수 상태를 건드리지 않는다).

```
(name, *extra, seed=20261101)
   │ crc32(name.encode("utf-8"))  → 32비트 정수
   ▼
SeedSequence(seed, spawn_key=(crc, *extra)) ──> default_rng ──> Generator
```

## 4. 의존 관계

- import: 표준 `zlib`, 외부 `numpy`.
- 이 파일을 쓰는 곳(grep `validation.keys`, 7건):
  - `src/swing_it/validation/ic.py:17` — `ic_permutation_null`(130줄)
  - `src/swing_it/book/nulls.py:18` — 9단계 널
  - `research/experiments/pead_optimizer_c0.py:42` — `SEED`, `keyed_rng`
  - `research/experiments/ml_forecast_common.py:17` — 재수출(주석: 이 연구의 난수는 모두 이 키 생성기)
  - 테스트: `tests/test_pead_optimizer_book_golden.py:33`, `tests/test_book_units.py:31`, `tests/test_pipeline_checks.py:141`

## 5. 함수별 심층 리뷰

### `keyed_rng` (12~14줄)
- **결정성**: 같은 `(name, extra, seed)` 면 항상 같은 스트림이다. `crc32` 는 플랫폼·파이썬 버전과 무관하게 안정적이다(내장 `hash()` 와 달리
  `PYTHONHASHSEED` 에 영향받지 않는다). 올바른 선택이다.
- **독립성**: `spawn_key` 가 다르면 SeedSequence 가 엔트로피를 섞어 통계적으로 독립인 스트림을 준다. `extra` 로 순열 번호·시나리오 번호를 넣는 사용법에 맞다.
- **충돌**: 이름이 다르더라도 `crc32` 가 같으면(32비트, 생일 문제로 약 7.7만 개 이름에서 50%) 같은 스트림이 된다. 이 레포의 이름 수(수십 개)에서는
  무시할 확률이다.
- **`extra` 제약**: SeedSequence 의 spawn_key 원소는 음이 아닌 정수여야 한다. 음수나 numpy 정수가 아닌 float 을 넣으면 예외다. 호출자는
  `range` 의 정수를 넣는다(`ic.py:130`).
- **numpy 버전 의존**: `default_rng` 의 비트 생성기(PCG64)와 `Generator` 메서드(`permutation`, `choice` 등)의 알고리즘이 numpy 메이저 버전에서
  바뀌면 같은 시드라도 값이 달라진다. 골든 테스트(`tests/test_pead_optimizer_book_golden.py`)가 이를 감지하는 역할을 한다. 이 모듈의 결함은 아니다.

## 6. 발견 사항 요약

발견 없음.

## 7. 테스트 커버리지

- `tests/test_book_units.py:237` `test_keyed_rng_is_the_prereg_seed`: `SEED == 20261101`, 같은 키 → 같은 값, 다른 `extra`·다른 이름 → 다른 값.
- `tests/test_ic_validation.py:122` `test_ic_null_does_not_depend_on_call_order`: 간접적으로 순서 무관성을 고정한다.
- `tests/test_pead_optimizer_book_golden.py`: 골든 재현(numpy 버전 변화 감지).
- `tests/test_pipeline_checks.py:141`: 파이프라인 검사에서 사용.

덮지 않는 경로: 음수·비정수 `extra` 의 예외(numpy 동작에 위임).
