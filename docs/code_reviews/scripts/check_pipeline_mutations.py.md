# `scripts/check_pipeline_mutations.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 90줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파이프라인 가드(`docs/PIPELINE.md`)와 그 주변 가드의 **변이 시험 러너**다. TOML 명세의 변이를 하나씩 소스에 넣고, 그 변이를 잡겠다고 선언한 pytest 시험이 정말 실패하는지 확인한 뒤 원본 바이트로 되돌린다.

존재 이유는 독스트링 첫 문단이다. "통과만 보는 시험은 규칙이 죽어도 초록이다(GUARDRAILS §4.5). … 앵커가 없으면 경고가 아니라 실패다 — 돌지 않은 변이는 아무것도 증명하지 않는다"(`check_pipeline_mutations.py:4-6`). `tests/test_check_guardrails.py` 가 "규칙에 위반을 주입하면 린트가 실패하는가"를 본다면, 이 러너는 한 단계 위에서 "가드 코드를 지우면 그 가드의 시험이 실패하는가"를 본다. `docs/PIPELINE.md:100` 이 이것을 CI 가 보는 다섯 번째 항목("가드 자체")으로 적는다.

CI 에서 두 번 돈다(`.github/workflows/ci.yml`).

- `pipeline-mutations` 잡(`ci.yml:10-26`): 파이썬 3.12, `pip install -e ".[dev]"`, `fetch-depth: 0`(린트 (k)의 원장 잘라내기 검사가 `origin/main` 을 요구), `run: python scripts/check_pipeline_mutations.py` — 기본 명세 `tests/pipeline_mutations.toml`.
- `research` 잡(`ci.yml:53-71`): `krx-quant-core[portfolio]` 를 커밋 `8286e3e` 로 깔고 cvxpy·clarabel 을 고정한 뒤 `run: python scripts/check_pipeline_mutations.py --spec tests/pipeline_mutations_core.toml`. core 최적화기가 있어야 도는 재생 시험의 변이라 기본 잡에서는 시험이 건너뛰어져 변이가 살아남기 때문이다(`tests/pipeline_mutations_core.toml:1`). 이 잡은 `fetch-depth` 기본값(얕은 체크아웃)이지만 core 명세의 가드 시험은 git 기준을 쓰지 않는다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `REPO` | 상수 `Path` | 스크립트 위 두 단계(레포 루트) | — | 28 |
| `SPEC` | 상수 `str` | `"tests/pipeline_mutations.toml"` (REPO 기준 상대) | — | 29 |
| `run_mutations` | 함수 | `(root: Path, spec: Path, *, python: str = sys.executable, say=print) → int` — 못 잡은·오류·선언 오류 변이 수(0 이면 전부 잡힘). 명세가 비었거나 기준선이 빨가면 1 | `FileNotFoundError`(spec 없음), `tomllib.TOMLDecodeError`, `UnicodeDecodeError`(대상 파일), `subprocess.TimeoutExpired`(600초 초과, 원본 복원 뒤 전파), `KeyError` 없음(`.get` 사용) | 38 |
| `main` | 함수 | `() → int` — `--spec PATH`(기본 `REPO/SPEC`), `run_mutations(REPO, spec)` 가 0 이면 0, 아니면 1 | 위 예외 전파 | 82 |

비공개 헬퍼:

- `_pytest(root, guards, python)` `:32-35` — `python -m pytest -q -x -p no:cacheprovider <guards…>` 를 `cwd=root`, 환경 `PYTHONPATH=<root>/src`·`PYTHONDONTWRITEBYTECODE=1`, `timeout=600` 으로 돌려 **반환 코드만** 돌려준다.

## 3. 데이터 흐름

**입력**

- 명세 TOML(`tests/pipeline_mutations.toml` 또는 `--spec`). 최상위 배열 `[[mutation]]`, 각 항목의 키:
  - `id`(문자열, 보고용), `why`(문자열, 실패 메시지용, 선택),
  - `guards`(pytest 노드 ID 목록, 필수, 비면 선언 오류),
  - `file`(root 기준 상대경로, 필수), `find`(대상 파일에 **정확히 1번** 나와야 하는 문자열, 필수), `replace`(대체 문자열, 필수 — 빈 문자열 허용).
- 대상 파일의 원본 바이트(UTF-8 로 디코딩).
- pytest 하위 프로세스의 반환 코드(0 통과, 1 시험 실패, 2 중단·수집 오류, 4 사용 오류, 5 수집 0건).
- DB·네트워크 접근은 없다. DataFrame 계약도 없다.

**처리** (`run_mutations` `:38-79`)

1. TOML 을 읽어 `mutation` 배열을 얻는다. 없거나 비면 "`[[mutation]]` 이 없다"를 말하고 1(`:40-43`).
2. **기준선**: 모든 변이의 `guards` 합집합(정렬)을 원본 소스에서 한 번에 돌린다. 0 이 아니면 "변이 전에 시험이 이미 빨갛다"를 말하고 1(`:44-47`). 늘 빨간 시험은 아무것도 증명하지 않는다는 원칙이다.
3. 변이마다(`:49-77`):
   - `guards`·`file`·`find`·`replace` 가 없으면 선언 오류로 `bad += 1`(`:51-54`).
   - 대상 파일이 없으면 `bad += 1`(`:55-59`).
   - 원본 바이트를 읽고 `find` 출현 수가 1 이 아니면 `bad += 1`(`:60-66`) — 앵커가 썩은 변이는 경고가 아니라 실패다.
   - `try` 안에서 치환한 바이트를 쓰고 그 변이의 `guards` 로 pytest 를 돌린 뒤, `finally` 로 원본 바이트를 다시 쓴다(`:67-71`).
   - 반환 코드가 **정확히 1** 일 때만 "잡힘"(`:72-73`). 0 이면 "시험이 초록이다 — 이 가드를 못 지킨다", 그 밖(2·4·5 등)이면 "실패가 아니라 오류로 끝났다"로 `bad += 1`(`:74-77`). 수집 오류(문법 오류 변이)를 잡힌 것으로 치면 아무 변이나 통과하기 때문이다(`tests/test_pipeline_mutation_runner.py:67-70`).
4. "변이 N개, 못 잡음·오류 M개"를 말하고 M 을 돌려준다(`:78-79`).

날짜 정렬·as-of·결측 처리 같은 시계열 단계는 없다.

**출력**

- 반환값: 실패 수(정수). `main` 은 0/1 로 접어 `sys.exit` 한다(`:86`, `:89-90`).
- `say` 로 변이별 한 줄(`[id] 잡힘` 또는 사유)과 요약을 출력한다. pytest 의 stdout/stderr 는 캡처해 버린다(`:35`) — 실패해도 어느 시험이 어떻게 됐는지는 출력되지 않는다.
- **부수효과: 작업 트리의 추적 파일을 제자리에서 고쳐 쓰고 되돌린다.** 대상에는 `src/` 모듈뿐 아니라 `scripts/check_guardrails.py`, `.github/workflows/ci.yml`, `docs/PIPELINE.md`, `tests/test_pipeline_ledgers.py`, 덧붙이기 전용 원장 `research/logs/pead_optimizer/PIPELINE.jsonl` 과 그 증거 `research/logs/pead_optimizer/B_verified.md` 가 들어 있다(§3 표). 복원은 원본 바이트 그대로지만 mtime 은 바뀐다.

```
spec.toml ──tomllib──→ [mutation...]
                          │
                          ├─ guards 합집합 ──→ _pytest(원본) ──≠0──→ "이미 빨갛다" → 1
                          │
                          └─ 각 m: 선언·파일·앵커(=1회) 검사 ──실패──→ bad+=1
                                   │
                                   ├─ write(file, text.replace(find, replace))
                                   ├─ _pytest(m.guards) ──→ code
                                   ├─ finally: write(file, original)
                                   └─ code==1 → 잡힘 | 0 → 초록(bad+=1) | 기타 → 오류(bad+=1)
                          ▼
                   "변이 N개, 못 잡음·오류 M개" → return M → main: exit(1 if M else 0)
```

### 명세 내용 (기준 커밋)

`tests/pipeline_mutations.toml` — 757줄, 변이 92개, `id` 중복 없음(두 명세 합쳐 grep 확인), 92개 모두 `why` 가 있다. 대상 파일 분포:

| 대상 파일 | 변이 수 |
|---|---|
| `src/swing_it/pipeline/gate.py` | 25 |
| `scripts/check_guardrails.py` | 17 |
| `src/swing_it/pipeline/checks.py` | 8 |
| `src/swing_it/book/accounting.py` | 7 |
| `src/swing_it/features/earnings_asof.py` | 5 |
| `.github/workflows/ci.yml` | 4 |
| `src/swing_it/book/costs.py` | 3 |
| `src/swing_it/validation/ic.py`, `src/swing_it/storage.py`, `src/swing_it/book/optimized.py`, `src/swing_it/book/context.py` | 각 2 |
| `tests/test_pipeline_ledgers.py`, `tests/real_db/test_b_json_reproduction.py`, `src/swing_it/validation/keys.py`, `src/swing_it/pipeline/stages.py`, `src/swing_it/pipeline/__main__.py`, `src/swing_it/features/universe.py`, `src/swing_it/diagnostics/hac.py`, `src/swing_it/book/riskmodel.py`, `src/swing_it/book/risk.py`, `src/swing_it/book/rank.py`, `src/swing_it/book/nulls.py`, `research/logs/pead_optimizer/PIPELINE.jsonl`, `research/logs/pead_optimizer/B_verified.md`, `examples/pipeline_rank_book.py`, `docs/PIPELINE.md` | 각 1 |

가드 시험 파일 분포(노드 ID 출현 수): `test_pipeline_gate.py` 36, `test_check_guardrails.py` 25, `test_book_units.py` 22, `test_pipeline_checks.py` 11, `test_pead_optimizer_book_golden.py` 5, `test_pipeline_ledgers.py` 4, `test_book_accounting_hand.py` 4, `test_read_prices_guard.py` 2, `test_pipeline_example_study.py` 2, `tests/real_db/test_b_json_reproduction.py` 2, `test_ic_validation.py` 1. 기본 명세가 부르는 `test_pead_optimizer_book_golden.py` 시험 4종(`rank_book_without_costs`, `parity_books`, `small_helpers`)은 `_needs_optimizer`/`replay_solver` 를 쓰지 않아 dev 환경에서도 돈다. `real_db/test_b_json_reproduction.py` 의 가드는 `compare_sections` 단위 시험이라 DB 없이 돈다(DB 가 필요한 시험은 `:167` 에서 `skipif`).

`scripts/check_guardrails.py` 대상 17개(199-314행 `lint-*` 15개, 576행 `new-runner-reads-prices-without-end`, 736행 `order-path-without-the-gate`)는 전부 린트 규칙 (k)·(l)과 `main` 연결이다. 규칙 (a)~(j)를 무력화하는 변이는 없다.

`tests/pipeline_mutations_core.toml` — 27줄, 변이 3개. 모두 `src/swing_it/book/optimized.py`(목적함수 선형항 제거, λ 맞춤 목표 이동, 얼린 몫 예산 무시), 가드는 `test_pead_optimizer_book_golden.py` 의 `test_optimized_book_matches_golden`·`test_nulls_and_boot_match_golden`(재생 솔버 필요).

## 4. 의존 관계

**import 하는 것**: 표준 라이브러리만 — `argparse`, `os`, `subprocess`, `sys`, `tomllib`(파이썬 3.11+), `pathlib.Path`(`:21-26`). 내부 모듈 import 없음(시험 대상은 하위 프로세스 pytest 가 import 한다).

**이 파일을 쓰는 곳** (repo 전체 grep)

- `.github/workflows/ci.yml:26` — `pipeline-mutations` 잡, 기본 명세.
- `.github/workflows/ci.yml:71` — `research` 잡, `--spec tests/pipeline_mutations_core.toml`.
- `tests/test_pipeline_mutation_runner.py:16-21` — `importlib` 로 로드하는 `runner` 픽스처, 이 러너의 시험 전부.
- `tests/test_check_guardrails.py:554-558` — `ci.yml` 에 위 두 `run:` 줄이 그대로 있는지 확인(`test_ci_runs_the_pipeline_mutations`).
- `tests/pipeline_mutations.toml:346-351` — `ci-drops-mutations` 변이가 `ci.yml` 의 이 러너 단계를 `run: "true"` 로 바꾸고 위 시험이 잡는지 본다(러너가 자기 자신의 CI 연결을 변이로 지킨다).
- `tests/pipeline_mutations.toml:1`, `tests/pipeline_mutations_core.toml:2` — 명세 머리 주석.
- 문서: `docs/PIPELINE.md:100`.

## 5. 함수별 심층 리뷰

### `_pytest(root, guards, python)` `:32-35`

`subprocess.run([python, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *guards], cwd=root, env=…, capture_output=True, text=True, timeout=600).returncode`.

- `PYTHONPATH` 를 `root/src` 로 **덮어쓴다**(기존 값에 붙이지 않는다). CI·로컬에서 `pip install -e .`/`uv` 환경이면 문제없고, 레포 루트는 `pyproject.toml` 의 `pythonpath = ["."]` 가 pytest 쪽에서 보탠다(`scripts.check_guardrails` 같은 import 가 그래서 된다).
- `PYTHONDONTWRITEBYTECODE=1` 과 `-p no:cacheprovider` 로 변이된 소스의 `.pyc`·`.pytest_cache` 를 남기지 않는다. 기존 `.pyc` 는 소스 mtime·크기로 무효화되므로, 변이 쓰기와 복원 쓰기가 mtime 을 바꾸는 한 낡은 바이트코드를 쓰지 않는다.
- `-x` 는 가드 여러 개 중 첫 실패에서 멈춘다. 잡힘 판정에는 하나의 실패로 충분하다.
- 출력은 캡처해 버린다. 실패 시 진단 정보가 남지 않는다(발견 2).
- 600초 초과 시 `TimeoutExpired` 가 `run_mutations` 의 `finally` 를 거쳐(원본 복원) 전파되고, 요약 없이 트레이스백으로 끝난다.

### `run_mutations(root, spec, *, python, say)` `:38-79`

하는 일은 §3 처리와 같다. 불변식과 경계:

- **빈 명세**: `mutation` 키가 없거나 빈 배열이면 1(`:41-43`). 시험 `test_empty_spec_is_a_failure`.
- **기준선 빨강**: 합집합 가드가 원본에서 실패하면 1(`:45-47`). 노드 ID 가 없거나(pytest 4) 가드가 수집 0건(pytest 5)이어도 같은 메시지 "이미 빨갛다"가 나온다 — 원인이 "시험 이름이 틀렸다"인데 "시험이 빨갛다"로 보고된다(발견 3). 가드가 기준선에서 **건너뛰어지면**(skip, 반환 0) 기준선은 통과하고, 변이 뒤에도 0 이라 "초록 — 못 지킨다"로 실패한다. 즉 건너뛰는 가드는 조용히 통과하지 않고 시끄럽게 실패한다. core 명세를 분리한 이유가 이것이다.
- **앵커 1회**: `text.count(find) != 1` 이면 실패(`:62-66`). `find` 가 빈 문자열이면 `count("")` 가 `len+1` 이라 역시 실패한다.
- **no-op 변이**: `find == replace` 를 따로 막지 않지만, 그 경우 가드가 초록이라 실패로 센다. 결과는 맞다.
- **잡힘 = 정확히 1**: 수집 오류(2)·사용 오류(4)·수집 0건(5)은 잡힘이 아니다(`:72-77`). 따라서 변이 작성자는 대상 모듈의 **import 를 깨지 않는** 앵커를 골라야 한다 — 모듈 수준 이름을 지우는 변이는 시험 모듈 수집 단계에서 깨져 2가 되고 "오류"로 실패한다. 설계 의도(문법 오류 변이를 잡힘으로 치지 않기)의 대가다.
- **복원**: `finally` 가 `write_bytes(original)` 로 원본 바이트를 되쓴다(`:70-71`). 예외(타임아웃·`KeyboardInterrupt`)에는 복원되지만, `SIGKILL`·`SIGTERM`(파이썬 기본 처리기는 `finally` 를 돌리지 않는다)·전원 차단이면 변이가 작업 트리에 남는다. 끝난 뒤 트리가 깨끗한지(`git diff --quiet`) 확인하지 않는다.
- **동시 실행**: 잠금이 없다. 같은 작업 트리에서 두 실행이 겹치면, B 가 A 의 변이가 들어간 상태의 파일을 `original` 로 읽고(`:60`) A 가 복원한 뒤 B 가 그 **변이된 바이트를 "원본"으로 되써서** 변이가 영구히 남는다. 대상에 덧붙이기 전용 원장(`research/logs/pead_optimizer/PIPELINE.jsonl`, 명세 363-368행)이 있어, 이 경로는 원장 손편집과 같은 결과를 낸다. CLAUDE.md 는 원장을 "코드만 덧붙인다. 손으로 고치지 않는다"고 하고 `.claude/settings.json` 의 `Edit` deny 로 막지만, 파이썬 쓰기는 그 deny 밖이다. `tests/test_check_guardrails.py:549` 독스트링에 따르면 pre-push 의 `ci-local` 이 `run:` 단계를 로컬에서 돌리므로 이 러너도 로컬 작업 트리에서 돈다(확인 필요). 운영 체크아웃 `~/git/swing-it` 에서 돌리면 quant-airflow 가 라이브 마운트한 소스(`storage.py` 등)가 몇 초씩 변이된 상태로 보인다(어떤 모듈을 import 하는지는 확인 필요).
- `say` 를 주입할 수 있어 시험에서 출력을 막는다.

### `main()` `:82-86`

`argparse` 설명은 독스트링 첫 줄. `--spec` 은 `Path` 이고 상대경로면 **현재 작업 디렉터리** 기준이다(`REPO` 기준이 아니다). CI 는 레포 루트에서 돌아 문제없지만, 다른 디렉터리에서 `--spec tests/…` 를 주면 `FileNotFoundError` 다. 기본값은 `REPO / SPEC` 라 어디서든 된다. 대상 파일·가드 노드 ID 는 `root=REPO` 기준이다.

### 모듈 독스트링 `:1-17`

명세 형식 예시와 실행법을 담는다. "약 1분"(`:16`)은 92개 변이 × pytest 기동을 고려하면 실측 근거가 문서에 없다(확인 필요 — 이 리뷰는 실행하지 않았다).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `scripts/check_pipeline_mutations.py:60-71` | 작업 트리의 추적 파일을 제자리에서 변이한다. 잠금·시작 전 깨끗한 트리 확인·끝난 뒤 `git diff` 확인이 없다. 같은 트리의 동시 실행은 변이된 바이트를 "원본"으로 읽어 영구히 되쓸 수 있고, `SIGKILL`·`SIGTERM` 은 변이를 남긴다. 대상에 덧붙이기 전용 원장 `research/logs/pead_optimizer/PIPELINE.jsonl`(`tests/pipeline_mutations.toml:363-368`)·증거 `B_verified.md`(`:354-360`)·`ci.yml` 이 포함된다 | 추적 파일을 임시 디렉터리로 복사(`git worktree add --detach` 또는 `git archive`)해 그 안에서 변이하고, 원 트리는 건드리지 않는다. 최소한 시작 시 대상 파일이 `git diff` 깨끗한지, 끝에 다시 깨끗한지 단언한다 |
| 2 | Low | `scripts/check_pipeline_mutations.py:34-35` | pytest 출력을 캡처해 버린다. CI 에서 "오류로 끝났다(pytest 2)"·"이미 빨갛다"가 나와도 원인(어느 시험, 어떤 트레이스백)이 로그에 없다 | 반환 코드가 기대와 다를 때 `stdout`/`stderr` 꼬리를 `say` 로 출력한다 |
| 3 | Low | `scripts/check_pipeline_mutations.py:45-47` | 기준선 실패를 반환 코드 구분 없이 "이미 빨갛다"로 보고한다. 노드 ID 오타·삭제(pytest 4·5)도 같은 메시지다. `tests/test_pipeline_mutation_runner.py:84-90` 은 앵커만 보고 가드 노드 ID 실재는 보지 않는다 | 기준선 코드가 4·5 면 "가드 노드 ID 를 찾지 못했다"로 구분하고, 시험에 `--collect-only` 로 노드 ID 실재를 확인하는 항목을 더한다 |
| 4 | Info | `tests/pipeline_mutations.toml:199-314`, `:576`, `:736` | 린트 대상 변이 17개가 전부 규칙 (k)(l)·`main` 연결이다. 위반 주입 시험이 없는 린트 규칙 (d)(f)(g)(h)에는 변이도 없다(`docs/code_reviews/scripts/check_guardrails.py.md` 발견 1) | 각 규칙 정규식을 무력화하는 변이를 시험과 함께 추가한다 |
| 5 | Info | `scripts/check_pipeline_mutations.py:72-77` | 잡힘이 반환 코드 1 뿐이라 import 를 깨는 변이는 원리상 잡힐 수 없다. 의도된 설계지만 명세 작성 규약으로 적혀 있지 않다 | 독스트링 명세 형식 아래에 "앵커는 대상 모듈의 import 를 깨지 않아야 한다"를 적는다 |
| 6 | Info | `scripts/check_pipeline_mutations.py:84` | `--spec` 상대경로가 CWD 기준이다 | `REPO` 기준으로 해석하거나 문서에 적는다 |
| 7 | Info | `scripts/check_pipeline_mutations.py:33` | `PYTHONPATH` 를 덮어써 호출자가 준 경로를 잃는다(현재 CI·로컬 설정에서는 영향 없음) | `os.pathsep` 로 기존 값에 붙인다 |

## 7. 테스트 커버리지

직접 시험: `tests/test_pipeline_mutation_runner.py`(90줄). 모두 `tmp_path` 의 가짜 프로젝트(`src/m.py` 의 `f(x) = x + 1`, `tests/test_m.py` 의 `test_f`·늘 통과하는 `test_blind`)에서 실제 하위 프로세스 pytest 를 돌린다.

| 시험 | 줄 | 덮는 경로 |
|---|---|---|
| `test_caught_mutation_passes_and_source_is_restored` | 44 | 잡힘(코드 1) → 반환 0, 원본 복원 |
| `test_blind_guard_is_a_failure` | 50 | 변이 뒤 초록(코드 0) → 실패, 원본 복원 |
| `test_unrun_mutation_is_a_failure_not_a_warning` | 56-64 | 앵커 없음, 앵커 여러 번, 파일 없음, `guards` 누락 → 각각 실패 |
| `test_syntax_error_mutation_does_not_count_as_caught` | 67 | 수집 오류(코드 2) → 잡힘이 아니다 |
| `test_empty_spec_is_a_failure` | 73 | 빈 명세 → 1 |
| `test_red_baseline_is_a_failure` | 77 | 기준선 빨강 → 1 |
| `test_every_declared_mutation_targets_a_real_anchor` | 84 | 실제 두 명세의 모든 `find` 가 대상 파일에 정확히 1번 — CI 러너 단계보다 먼저 앵커 부패를 잡는다 |

간접: `tests/test_check_guardrails.py:554-558`(`ci.yml` 에 두 실행 줄이 있는지), 명세의 `ci-drops-mutations` 변이(그 시험이 실제로 잡는지).

덮지 않는 경로:

- 예외 중 복원(`TimeoutExpired`·`KeyboardInterrupt`)과 동시 실행.
- 반환 코드 4·5(노드 ID 없음·수집 0건)의 구분.
- 가드가 skip 될 때 "초록 — 못 지킨다"로 실패하는 경로(설계 의도이나 시험 없음).
- `main()` 의 인자 처리·종료 코드 접기.
- 실제 명세의 가드 노드 ID 실재(앵커만 정적으로 확인하고, 노드 ID 는 CI 실행에서야 드러난다).
