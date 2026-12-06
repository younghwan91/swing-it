# 타입 있는 설정과 스키마 (`swing_it.settings`, `swing_it.schemas`)

환경 변수와 운영용 매직 넘버, dict 모양의 입출력을 타입 있는 정의 한곳에 모은 리팩터의 설계 기록이다.
런타임 동작은 바이트 단위로 같다. 값, 기본값, 우선순위, 예외, `os.environ` 되쓰기까지 전부 그대로다.

## 1. 무엇을 모았나

### 환경 변수 → `swing_it.settings.Settings`

| 변수 | 상수 | 필드 | 읽는 곳(위임) | 규칙(전과 같음) |
|---|---|---|---|---|
| `KR_QUANT_DB` | `ENV_KR_QUANT_DB` | `kr_quant_db` | `storage.load_env_db`·`storage.db_default` | 비거나 없으면 SQLite. `.env` 는 `load_env_db()` 를 부를 때만 읽고, 찾은 값을 `os.environ` 에 되쓴다 |
| `ANTHROPIC_API_KEY` | `ENV_ANTHROPIC_API_KEY` | `anthropic_api_key` | `news.judge._api_key`·`news.labelset._key` | 빈 값은 없는 것과 같다. judge 는 없으면 `../quant-airflow/.env` 를 읽는다. labelset 은 `SystemExit` |
| `SWING_DART_DBS` | `ENV_SWING_DART_DBS` | `swing_dart_dbs` | `features.catalysts.dart_db_paths` | `os.pathsep` 로 나누고 빈 항목은 버린다. 비면 `DEFAULT_DART_DBS` |
| `OMP_NUM_THREADS` | `ENV_OMP_NUM_THREADS` | `omp_num_threads` | `book.pool.fork_pool` | **있는지만** 본다. 빈 값도 경고하지 않는다 |

`Settings` 는 환경에 있는 문자열을 그대로 담는다. 없으면 `None`, 빈 값은 `""` 다. 빈 값을 어떻게 볼지는
호출 지점마다 달라서(`fork_pool` 만 존재 여부를 본다) 해석은 호출 지점에 남겼다. DSN 과 API 키는 `repr` 에 찍지 않는다.

### HTTP 정책 → `swing_it.settings.HttpPolicy`

| 인스턴스 | 쓰는 곳 | 타임아웃 | 시도 | 대기 | 재시도 상태 |
|---|---|---|---|---|---|
| `JUDGE_HTTP` | `BatchJudge._http` (멱등 GET·count_tokens) | 120.0 초 | 6 | 5.0 초부터 ×2, 상한 300.0 초 (5·10·20·40·80) | 429·500·502·503·529 |
| `JUDGE_CREATE_HTTP` | `BatchJudge.submit` (배치 생성) | 120.0 초 | 61 (재시도 60) | 60.0 초부터 ×2, 상한 600.0 초, `retry-after` 우선 | 429 만 |
| `LABELSET_HTTP` | `labelset._post` | 180 초 | 4 | 5·10·15 초 (선형, `5 * n`) | 429·500·502·503·529 + 네트워크 오류·JSON 아님 |

배치 크기 `JUDGE_BATCH_CHUNK = 10_000` 도 여기로 옮겼다. 옛 이름 `judge.CHUNK`·`CREATE_429_DELAY`·
`CREATE_429_MAX_DELAY`·`CREATE_429_RETRIES` 는 별칭으로 남는다. `submit()` 이 실행 시점에 모듈 전역을 읽고,
테스트가 `CREATE_429_RETRIES` 를 monkeypatch 하기 때문이다. labelset 의 `180`·`5` 는 원래 정수라 정수로 두었다.

`BatchJudge.wait()` 의 폴링 간격(30 초부터 ×1.5, 상한 600 초)은 옮기지 않았다. 시도 횟수 상한이 없는 폴링이라
`HttpPolicy` 모양에 맞지 않고, 이미 인자 기본값으로 드러나 있으며 테스트에서 주입할 수 있다.

### dict 입출력 → `swing_it.schemas`

키가 코드에 고정된 레코드에만 `TypedDict` 를 붙였다.

- 뉴스 판정: `BatchRequest`·`BatchRequestParams`·`JudgeRequestParams`(요청), `CostEstimate`(추정 비용),
  `BatchStateEntry`(`<run>.state.json` 의 `batches` 항목), `UncertainSubmit`(`uncertain_submits` 항목)
- labelset: `LabelFields`(`FIELDS` 다섯 필드), `MessagesRequest`(동기 Messages 본문)
- 검증: `ICSummary`(`ic_summary`), `SurvivorshipReport`·`IndexSummary`(`survivorship_report`)

어노테이션 전용이다. 모듈은 `TYPE_CHECKING` 아래에서만 import 하고, 값은 계속 평범한 `dict` 다.
그래서 예전에 쓴 JSON·상태 파일도 그대로 읽힌다. 빠질 수 있는 키는 `NotRequired` 로 적었다. 수집 뒤에 붙는
`usage`·`measured_usd`, 옛 상태 파일에 없는 `input_hashes` 가 그렇다. 런 요약(`run()`·`_finish()`)이나
labelset `report()` 처럼 키가 경로마다 달라지거나 동적으로 만들어지는 dict 에는 붙이지 않았다.

`schemas.py` 는 `from __future__ import annotations` 를 쓰지 않는다. Python 3.11 의 `TypedDict` 는
어노테이션이 문자열이면 `NotRequired` 를 알아보지 못하고 필수 키로 센다.

## 2. 왜 pydantic 이 아니라 dataclass 인가

- **새 의존성 금지.** `storage.py` 는 quant-airflow 의 라이브 마운트(`/opt/swing-it:ro`)에서 import 된다.
  그쪽 이미지에 없는 패키지를 끌어오면 swing-it 테스트는 초록인데 운영 DAG 가 깨진다. `settings.py` 는 표준 라이브러리만 쓴다.
- **검증할 것이 없다.** 값은 전부 문자열이거나 코드에 박힌 상수다. 형 변환·검증 계층이 하는 일이 없다.
- **동작 동일성.** pydantic 모델은 빈 문자열과 숫자를 강제 변환하거나 기본값을 다르게 다룰 수 있다.
  frozen dataclass 는 받은 값을 그대로 담는다.

## 3. 호출 시점에 읽는다

`load_settings()` 는 부를 때마다 `os.environ` 을 새로 읽는다. import 할 때 캐시하지 않는다.

- `load_env_db()` 가 `.env` 의 값을 `os.environ` 에 되쓰면, 다음 `db_default()` 가 그 값을 봐야 한다.
- 테스트는 `monkeypatch.setenv`/`delenv` 로 환경을 바꾼다. 모듈 전역에 캐시하면 이 변경이 보이지 않는다.
- 읽기 비용은 dict 조회 네 번이라 핫 루프 밖에서는 무시할 만하다. 쓰는 곳은 모두 루프 밖이다.

`load_settings(environ={...})` 로 다른 매핑을 넘기면 프로세스 환경 대신 그것을 읽는다(테스트용).

## 4. 일부러 옮기지 않은 것

사전등록된 연구 상수는 옮기지 않았다. ADV 문턱, 보유 기간, 시드, 비용 bp, `strategies/`·`validation/`·`book/`·`research/` 의
합격 바와 임계값이 여기에 든다. 이 값들은 사전등록 실험의 일부다(`docs/GUARDRAILS.md`). 등록한 코드 옆에 있어야
커밋 이력과 원장(`TRIALS.jsonl` 등)에서 어떤 값으로 돌렸는지 추적된다. 설정 모듈로 옮기면 "운영 설정"처럼 보여
결과를 본 뒤 손대기 쉬워진다.

`judge.MAX_ATTEMPTS`(쌍별 판정 시도 3회)도 HTTP 정책이 아니라 판정 원장 규칙이라 그대로 두었다.
`scripts/`·`research/` 의 `os.environ["KR_QUANT_DB"]` 직접 읽기도 이번 범위 밖이다(`src` 만 정리했다).

## 5. 새 설정을 더하는 법

1. `settings.py` 에 변수 이름 상수 `ENV_<NAME> = "<NAME>"` 를 더한다.
2. `Settings` 에 `str | None` 필드를 더한다. 비밀이면 `field(default=None, repr=False)` 로 둔다. 해석(정수 변환, 분할,
   빈 값 처리)은 호출 지점에서 한다. 정말 공통이면 `Settings` 에 메서드나 프로퍼티로 더한다.
3. `load_settings()` 에서 `env.get(ENV_<NAME>)` 로 채운다.
4. 호출 지점은 `load_settings().<field>` 를 부른다. 모듈 import 시점에 읽지 않는다.
5. `tests/test_settings.py` 에 기본값·우선순위 테스트를 더하고, `ARCHITECTURE.md` §6 환경 변수 표에 한 줄을 더한다.

HTTP 호출 지점이 새로 생기면 `HttpPolicy` 인스턴스를 하나 만든다. 테스트에는 값을 리터럴로 적어
설정 쪽 값이 조용히 바뀌면 깨지게 한다.
