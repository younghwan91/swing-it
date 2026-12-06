# `src/swing_it/book/pool.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 15줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

북 계산(순열 널, 위험모델 빌드)을 여러 프로세스로 나눌 때 쓰는 포크 풀 팩토리다. 모듈 docstring(1행)이 설계를 밝힌다. "작업 입력은 ``initializer`` 로 넘긴다 — 포크라 복사·피클이 없고, 부모에 전역 상태가 남지 않는다."

- 큰 `Ctx`(코드×날짜 패널 여러 장)를 작업마다 피클하지 않으려고 `fork` 시작 방식을 고정한다. 작업자는 부모 메모리를 copy-on-write 로 물려받는다.
- 입력은 `initializer(*initargs)` 가 작업자 전역에 심는다(`nulls._set_job`, `riskmodel._set_ctx`). 부모 프로세스에서는 그 초기화 함수를 부르지 않으므로 부모 전역은 깨끗하게 남는다(`tests/test_book_units.py:396` 이 확인).
- 레포 CLAUDE.md "실행 환경 함정"에 따르면, 스레드 수 환경변수 없이 작업자를 띄우면 16코어에 스레드 190개가 경합했다. 이 모듈은 그 사고를 경고로 막는다(12~14행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `fork_pool` | 함수 | `(workers: int, initializer: Callable[..., None], initargs: tuple[Any, ...])` → `multiprocessing.pool.Pool` | 경고 `RuntimeWarning`(`OMP_NUM_THREADS` 없음). `fork` 가 없는 플랫폼(Windows)에서는 `ValueError`(표준 라이브러리) | 11 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: 작업자 수, 초기화 함수, 초기화 인자(보통 `_PermJob`·패널 사전 하나). 환경변수 `OMP_NUM_THREADS` 를 읽는다.
- 처리:
  1. `os.environ` 에 `OMP_NUM_THREADS` 가 없으면 `RuntimeWarning` 을 낸다(`pool.py:13-14`). `stacklevel=2` 라 경고 위치는 호출자다.
  2. `mp.get_context("fork").Pool(workers, initializer=..., initargs=...)` 를 돌려준다(`pool.py:15`).
- 출력: 풀 객체. 호출자가 `with` 로 닫는다(`nulls.py:109`, `riskmodel.py:221`).

```
env OMP_NUM_THREADS? ──없음──> RuntimeWarning
          │
          v
mp.get_context("fork").Pool(workers, initializer(*initargs))
          │
          v
작업자: 부모 메모리 상속(복사 없음) + 전역 _JOB/_CTX 설정 → imap_unordered
```

## 4. 의존 관계

- import: `multiprocessing`, `os`, `warnings`, `typing`(표준 라이브러리만).
- 쓰는 곳(grep, 3곳):
  - `src/swing_it/book/nulls.py:16,109` — `permutation_nulls` 의 순열 작업.
  - `src/swing_it/book/riskmodel.py:20,221` — `build_models` 의 격자일별 위험모델 빌드.
  - `tests/test_book_units.py:405` — 경고 시험.

## 5. 함수별 심층 리뷰

### `fork_pool(workers, initializer, initargs)` (11~15행)

- 하는 일: 스레드 경합 경고를 낸 뒤 fork 풀을 만든다.
- 전제: POSIX 에서 실행한다. `fork` 컨텍스트는 macOS 에서 동작은 하지만 Objective-C 런타임·일부 BLAS 와 충돌할 수 있다. 이 레포는 Linux 에서만 돈다.
- 경계값:
  - `workers <= 0` 이면 `multiprocessing` 이 `ValueError` 를 던진다. 이 함수는 미리 막지 않는다.
  - `OMP_NUM_THREADS` 가 있기만 하면 값을 보지 않는다. `OMP_NUM_THREADS=16` 이어도 경고가 없다(13행은 `in os.environ` 만 본다).
  - 레포 CLAUDE.md 는 `NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1` 둘 다 필수라고 적는다. 이 함수는 `NUMBA_NUM_THREADS` 를 보지 않는다. 북 모듈은 numba 를 쓰지 않는다. 그래도 core 레이어(`krx_quant_core` 의 `fast` extra)가 numba 를 쓰면 같은 경합이 생길 수 있다. 확인 필요.
  - 부모가 이미 BLAS 스레드 풀을 띄운 뒤 fork 하면 작업자 안의 BLAS 가 멈출 수 있다는 것은 알려진 위험이다. 지금 호출자는 numpy 선형대수(`riskmodel._build` 의 core `build_risk_model`, `o_target` 의 솔버)를 작업자 안에서 돌린다. 경고 메시지가 "1 로 띄운다"를 권하므로, 권고를 따르면 위험이 줄어든다.
- 발견 사항: 위 두 경계(값 미검사, NUMBA 미검사).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/book/pool.py:13` | `OMP_NUM_THREADS` 가 있기만 하면 통과한다. 값이 1 이 아닐 때(예: 16) 경고 목적(스레드 경합 방지)을 놓친다. | `os.environ.get("OMP_NUM_THREADS") != "1"` 일 때 경고한다. |
| 2 | Low | `src/swing_it/book/pool.py:13` | 레포 CLAUDE.md 가 필수로 적은 `NUMBA_NUM_THREADS` 를 보지 않는다. 작업자 안에서 core 의 numba 경로를 타면 경합이 경고 없이 생긴다(확인 필요: 북 경로가 numba 를 타는지). | 같은 경고에 `NUMBA_NUM_THREADS` 도 넣는다. |

## 7. 테스트 커버리지

- `tests/test_book_units.py:403` `test_fork_pool_warns_without_the_thread_cap` — 환경변수를 지운 상태에서 경고가 나는지 본다.
- `tests/test_book_units.py:396` `test_permutation_null_leaves_no_state_in_the_parent` — 풀을 쓴 뒤 부모의 `nulls._JOB` 이 `None` 으로 남는지 본다.
- 덮지 않는 것: 값이 1 이 아닌 경우, `workers` 경계값.
