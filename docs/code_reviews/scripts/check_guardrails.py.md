# `scripts/check_guardrails.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 1057줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

CI 단계로 도는 **가드레일 경계 린트**다. 표준 라이브러리만 쓰고(`ast`·`os`·`re`·`sys`·`pathlib`, 규칙 안에서 `subprocess`), 레포 트리를 정적으로 읽어 연구 규율 위반을 찾는다. exit 0 = 위반 없음, exit 1 = 위반(`check_guardrails.py:28`).

존재 이유는 모듈 독스트링에 적혀 있다. "CI 는 특정 연구가 가드레일을 '썼는지'는 못 막지만, 아래 … **구조적 경계**는 기계적으로 지킬 수 있다"(`:4-5`). `docs/GUARDRAILS.md` §5 로드맵 item 5("경계 린트")를 코드로 옮긴 것이 출발점이고(`:4`), 그 뒤 §4 공백 2·5·6·7 해소(규칙 (e)(f)(g))와 `docs/PIPELINE.md` 의 11단계 순서 강제(규칙 (k))·주문 경로 게이트(규칙 (l))가 같은 파일에 쌓였다.

린트를 검사하는 테스트를 두는 이유도 독스트링에 있다. "각 규칙에 위반을 주입해 실제로 실패하는지 확인한다 — 규칙이 죽어도 초록인 상태를 실제로 겪었기 때문이다((e) 참조)"(`:22-23`). 근거 사건은 `docs/GUARDRAILS.md` §4 공백 5 의 ① — 규칙 (e)가 파일 단위라 민감도 격자 18·27칸이 다중검정 원장을 우회했는데 CI 가 초록이었다(GUARDRAILS.md 186-214행). 같은 원칙을 CLAUDE.md 가 "규칙을 고치면 `tests/test_check_guardrails.py` 에 위반을 주입하는 테스트를 같이 넣는다"로 고정했다.

CI 에서는 `.github/workflows/ci.yml:46-47` 의 `test` 잡(파이썬 3.11·3.12·3.13 매트릭스)이 `python scripts/check_guardrails.py` 로 돌린다. 규칙 (k)의 원장 잘라내기 검사 때문에 그 잡은 `fetch-depth: 0` 으로 받는다(`ci.yml:34-36`).

### 규칙 일람 (main() 호출 순서, `:1027-1043`)

| 규칙 | 함수 | 스캔 범위 | 방식 | 위반 태그 |
|---|---|---|---|---|
| (a) | `check_src_no_research_import` `:84` | `src/swing_it/**/*.py` | 줄 정규식 | `[boundary]` |
| (b) | `check_gates_have_verdict` `:95` | `research/experiments/*_gate.py`(비재귀) | 파일 존재 | `[verdict]` |
| (c) | `check_no_literal_verdict` `:113` | `research/experiments/**/*.py` | 줄 정규식 | `[reporter]` |
| (d) | `check_no_raw_earnings_select` `:143` | 레포 전체 `*.py` | 줄 정규식 | `[earnings]` |
| (e) | `check_gates_record_trials` `:186` | `research/experiments/**/*.py` | AST 호출 노드 | `[trials]` |
| (f) | `check_gates_use_shared_harness` `:225` | `research/experiments/*_gate.py` | 파일 전체 정규식 | `[harness]` |
| (g) | `check_no_raw_price_select` `:272` | 레포 전체 `*.py` | 줄 정규식 | `[universe]` |
| (g2) | `check_no_survivor_only_join` `:291` | 레포 전체 `*.py` | 파일 전체 정규식(200자 창) | `[universe]` |
| (h) | `check_verdicts_have_runner` `:975` | `research/logs/*/VERDICT.md` | 등록 맵 + 문자열 | `[orphan-verdict]` |
| (k) 선언 | `check_pipeline_declared` `:798` | `research/**`·`scripts/**` | AST(별칭·지역 함수 추적) | `[pipeline]` |
| (l) | `check_order_path_gated` `:898` | `src`·`research`·`scripts`·`examples` | 정규식 선필터 + AST | `[order]` |
| (k) 원장 | `check_pipeline_ledgers` `:824` | `research/logs/*` | `gate.verify` + 폴더 검사 | `[pipeline]` |
| (k) 덧붙이기 | `check_pipeline_ledgers_append_only` `:836` | 기준 ref 의 `research/logs/**/PIPELINE.jsonl` | `git show` 접두 비교 | `[pipeline]` |
| (i) | `check_commit_identity` `:927` | 최근 커밋 30개 | `git log` | `[identity]` |
| (j) | `check_ml_forecast_sources` `:1009` | `research/experiments/ml_forecast_*.py` | 줄 정규식 | `[ml-source]` |

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `REPO` | 상수 `Path` | 스크립트 위 두 단계(레포 루트) | — | 40 |
| `SRC` | 상수 `Path` | `REPO/src/swing_it` | — | 41 |
| `EXPERIMENTS` | 상수 `Path` | `REPO/research/experiments` | — | 42 |
| `LOGS` | 상수 `Path` | `REPO/research/logs` | — | 43 |
| `GATE_EXEMPT` | 상수 `set[str]` | `{"prop_gate", "survivorship_bias_gate"}` — (b)(e)(f) 면제 | — | 50 |
| `GATE_LOG_OVERRIDE` | 상수 `dict[str,str]` | `{"pead_gate": "pead_concentrated"}` — (b) 로그 폴더 이름 예외 | — | 58 |
| `VERDICT_RUNNER` | 상수 `dict[str,str]` | 로그 폴더 → `research/experiments/` 러너 파일명 8건 — (h) | — | 320 |
| `PIPELINE_GRANDFATHER` | 상수 `frozenset[str]` | (k) 선언 면제 30파일(main 에 실재) | — | 345 |
| `PIPELINE_GRANDFATHER_ELSEWHERE` | 상수 `frozenset[str]` | (k) 선언 면제 — 2026-11-02 당시 main 밖 파일(fcs·ml-forecast·PR #18) | — | 378 |
| `PIPELINE_LOGS_GRANDFATHER` | 상수 `frozenset[str]` | `PIPELINE.jsonl` 없어도 되는 로그 폴더 14개 | — | 460 |
| `check_src_no_research_import` | 함수 | `() → list[str]` | `UnicodeDecodeError`(비 UTF-8 파일) | 84 |
| `check_gates_have_verdict` | 함수 | `() → list[str]` | — | 95 |
| `check_no_literal_verdict` | 함수 | `() → list[str]` | `UnicodeDecodeError` | 113 |
| `check_no_raw_earnings_select` | 함수 | `() → list[str]` | `UnicodeDecodeError` | 143 |
| `check_gates_record_trials` | 함수 | `() → list[str]` | 파싱 실패는 위반 문장으로 보고(삼키지 않음) | 186 |
| `check_gates_use_shared_harness` | 함수 | `() → list[str]` | `UnicodeDecodeError` | 225 |
| `check_no_raw_price_select` | 함수 | `() → list[str]` | `UnicodeDecodeError` | 272 |
| `check_no_survivor_only_join` | 함수 | `() → list[str]` | `UnicodeDecodeError` | 291 |
| `check_pipeline_declared` | 함수 | `() → list[str]` | `_load_gate` 의 `ImportError`; 파싱 실패는 위반 문장 | 798 |
| `check_pipeline_ledgers` | 함수 | `() → list[str]` | `_load_gate` 의 `ImportError`; `LedgerCorrupt` 는 `gate.verify` 가 문장으로 바꾼다 | 824 |
| `check_pipeline_ledgers_append_only` | 함수 | `() → list[str]`; 환경변수 `PIPELINE_BASE_REF`(기본 `origin/main`)·`CI` 를 읽는다 | git 없음·비저장소는 `[]` | 836 |
| `check_order_path_gated` | 함수 | `() → list[str]` | 파싱 실패는 조용히 건너뜀 | 898 |
| `check_commit_identity` | 함수 | `() → list[str]` | git 오류는 `""` 로 삼킴 | 927 |
| `check_verdicts_have_runner` | 함수 | `() → list[str]` | — | 975 |
| `check_ml_forecast_sources` | 함수 | `() → list[str]` | — | 1009 |
| `main` | 함수 | `() → int` (0 통과, 1 위반) — 위반을 stdout 에 출력 | 위 함수들의 예외가 그대로 전파 | 1027 |

비공개 헬퍼·상수:

- `_IMPORT_RESEARCH` `:65` — (a) 정규식 `^\s*(?:import\s+research\b|from\s+research\b)`.
- `_LITERAL_VERDICT` `:67` — (c) 정규식, 따옴표로 바로 둘러싸인 `PASS|FAIL|PASSED|FAILED`.
- `_SKIP_DIRS` `:72` — `__pycache__`·`.venv`·`node_modules`·`.claude`·`.git`.
- `_iter_py(root)` `:75` — `root.rglob("*.py")` 정렬, **root 기준 상대경로**의 부분에 `_SKIP_DIRS` 가 있으면 제외.
- `_RAW_EARNINGS` `:136`, `_EARNINGS_READ_EXEMPT` `:137` — (d) 정규식과 면제 2파일.
- `_LEDGER_ENTRYPOINTS` `:174` — `("prop_gate", "gate_sim")`.
- `_called_name(node)` `:177` — `Name.id` 또는 `Attribute.attr`(별칭 미해석).
- `_USES_HARNESS` `:222` — (f) 정규식 `\bprop_gate\s*\(`.
- `_RAW_PRICES` `:244`, `_PRICE_READ_EXEMPT` `:245` — (g) 정규식과 면제 4파일.
- `_SD_JOIN_STOCKS` `:263`, `_JOIN_RULE_EXEMPT` `:266` — (g2) 정규식과 면제 2파일.
- `_IRREPRODUCIBLE_MARKER` `:333` — `"재현 불가 고지"`.
- `_DATA_READS` `:478`, `_BACKTEST_NAMES` `:483`, `_BEFORE_GATE_OK` `:485`, `_PARSER_NAME` `:491` — (k) 호출 분류표.
- `_load_gate()` `:494` — `src` 를 `sys.path` 맨 앞에 넣고 `swing_it.pipeline.gate` 를 import.
- `_is_bt_call(name)` `:504` — `_BACKTEST_NAMES` 이거나 이름에 `"backtest"` 포함.
- `_is_data_call(name)` `:508` — `_DATA_READS` ∪ `{"connect"}` ∪ 백테스트.
- `_Names` `:512` — import 별칭·모듈 별칭·최상위 `x = y` 재할당을 풀어 호출 이름을 돌려주고, `require_stage` 가 진짜 게이트인지 판정.
- `_is_main_guard(node)` `:557` — `__name__` 이 양변 어디든 있는 `if` 비교.
- `_import_time(tree)` `:565` — import 때 실행되는 노드를 낸다.
- `_calls_in(node)` `:586` — 이 자리에서 실행되는 호출(안쪽 함수 본문 제외).
- `_functions(tree)` `:603` — 최상위 `def`/`async def` 이름 → 노드.
- `_reaches_data(body, funcs, names, seen)` `:607` — 지역 함수를 따라가며 데이터 호출에 닿는지.
- `_default_arg_problem(tree, names)` `:623` — 기본 인자 안 소문자 호출 금지.
- `_import_time_problem(tree, names)` `:639` — import 때 데이터 접근 사유.
- `_gate_expr(stmt)` `:655`, `_is_gate_call(stmt, names)` `:660` — 문장이 `require_stage(*PIPELINE)` 인가.
- `_before_gate_ok(call, name)` `:671` — 게이트 앞에 허용되는 호출.
- `_gate_comes_first(body, funcs, names, seen)` `:679` — 진입점에서 게이트가 다른 호출보다 먼저인가(3값).
- `_stage_literal(node, tree)` `:712`, `_module_constant(tree, name)` `:722` — 선언 리터럴 해석.
- `_has_main_guard(tree)` `:730`, `_library_runs_at_import(tree, names)` `:743` — 라이브러리 선언 검증.
- `_pipeline_problem(tree, gate, names, calls)` `:750` — (k) 파일 하나의 위반 사유.
- `_call_nodes(tree)` `:790`, `_touches_data(names, calls)` `:794`.
- `_ORDER_MODULES` `:870`, `_ORDER_API_ID` `:871`, `_ORDER_CALLS` `:872`, `_ORDER_HINT` `:873`, `_order_use(tree)` `:876` — (l).
- `_ML_FORBIDDEN` `:1004` — (j) 금지 원천 정규식.

## 3. 데이터 흐름

**입력**

- 파일 시스템: `REPO` 아래 `.py` 원문(UTF-8 로 읽는다, 각 규칙이 `read_text(encoding="utf-8")`), `research/logs/*/VERDICT.md`, `research/logs/*/PIPELINE.jsonl` 과 그 증거 파일(`gate.verify` 가 해시로 읽는다).
- git: `git rev-parse`·`ls-tree`·`show`(규칙 (k) 덧붙이기, 기준 ref), `git config --get user.email`·`git log -30 --format=%h %ae %ce`(규칙 (i)).
- 환경변수: `PIPELINE_BASE_REF`(기본 `origin/main`, `:844`), `CI`(기준 ref 가 없을 때 실패로 볼지, `:855`).
- 내부 모듈: `swing_it.pipeline.gate`(`_STUDY` 정규식, `Stage`, `Stage.parse`, `Stage.BACKTEST`, `LEDGER_NAME = "PIPELINE.jsonl"`, `verify`). `_load_gate` 가 `src` 를 `sys.path` 에 넣어 패키지 설치 없이 읽는다(`:494-501`). `gate.py` 는 표준 라이브러리만 쓴다는 약속을 `tests/test_pipeline_gate.py:921-926` 가 지킨다.
- DB·네트워크 접근은 없다. DataFrame 계약도 없다 — 이 스크립트는 코드·문서·원장 텍스트만 본다.

**처리**

1. 각 `check_*` 가 독립적으로 파일 목록을 만든다. 공통 열거자 `_iter_py` 는 정렬된 `rglob` 이라 출력 순서가 결정적이다(`:75-81`). 루트 기준 상대경로로 `_SKIP_DIRS` 를 판단해, 레포가 `.claude/...` 아래 놓여도 스캔이 비지 않는다(`:77-79`).
2. 텍스트 규칙 (a)(c)(d)(g)(j)는 줄 단위로 정규식을 대고, 줄 머리 `#` 주석 줄을 건너뛴다((c)는 인라인 `#` 이후도 잘라낸다, `:122`). (g2)(f)는 파일 전체 텍스트에 정규식을 댄다.
3. AST 규칙 (e)(k)(l)은 `ast.parse` 뒤 호출 노드를 본다. (k)는 `_Names` 로 별칭을 풀고, 최상위 지역 함수를 따라가며 "import 때 데이터 접근"과 "진입점에서 게이트가 먼저인가"를 판정한다.
4. 원장 규칙 (k)는 `gate.verify(root=REPO)` 결과 문장을 그대로 싣고(`:827`), 면제 밖 로그 폴더에 `PIPELINE.jsonl` 이 있는지 보고(`:828-832`), 기준 ref 의 원장 바이트가 현재 원장의 접두인지 본다(`:858-865`).
5. 날짜 정렬·as-of·shift 같은 시계열 처리는 없다. "날짜"가 개입하는 곳은 면제 목록의 기준일(2026-11-02, `:343`)과 `read_prices(end=)` 요구(2026-09-14 애프터마켓 오염 대비, `:779-780`)뿐이다.

**출력**

- 각 `check_*` 는 `"[태그] 경로:줄 — 사유"` 문자열 리스트를 돌려준다.
- `main()` 은 전부 이어 붙여, 있으면 `"가드레일 린트 실패 — 위반 N건"` 과 항목을 출력하고 1, 없으면 통과 문장을 출력하고 0 을 돌려준다(`:1045-1053`). `__main__` 에서 `sys.exit(main())`(`:1056-1057`).
- 부수효과: `_load_gate` 의 `sys.path.insert(0, src)`(`:497-498`), `git` 하위 프로세스(읽기 전용 명령만). 파일 쓰기 없음.

```
REPO 트리 ──┬─ src/swing_it/*.py ──────────── (a) 줄 정규식 ─────────────┐
            ├─ research/experiments/*_gate.py ─ (b) VERDICT 존재, (f) prop_gate( ┤
            ├─ research/experiments/**.py ──── (c) 리터럴 판정, (e) AST config= ┤
            ├─ 모든 *.py ───────────────────── (d)(g) 줄 SQL, (g2) 200자 JOIN ─┤
            ├─ research/logs/*/VERDICT.md ──── (h) VERDICT_RUNNER/고지 문구 ──┤
            ├─ research/**, scripts/** ─AST─→ _Names → _pipeline_problem (k) ┤──→ violations: list[str]
            ├─ src,research,scripts,examples ─ (l) _ORDER_HINT → _order_use ──┤         │
            ├─ research/logs/*/PIPELINE.jsonl ─ gate.verify + 폴더 검사 (k) ──┤         ▼
            ├─ git show <base>:…PIPELINE.jsonl ─ 접두 비교 (k) ──────────────┤   main(): print, exit 0/1
            ├─ git log -30 / config user.email ─ (i) ──────────────────────┤
            └─ research/experiments/ml_forecast_*.py ─ (j) 줄 정규식 ────────┘
```

## 4. 의존 관계

**import 하는 것**

- 표준 라이브러리: `ast`, `os`, `re`, `sys`, `pathlib.Path`(`:34-38`), 규칙 안 지역 import `subprocess`(`:842`, `:929`).
- 내부: `swing_it.pipeline.gate`(`:499`, `_load_gate` 안에서 지연 import). 패키지 `swing_it/__init__.py` 는 `__version__` 만 정의해 무거운 의존을 끌어오지 않는다.

**이 파일을 쓰는 곳** (repo 전체 grep, `.py`·`.yml`·`.toml`)

- `.github/workflows/ci.yml:47` — `test` 잡 `run: python scripts/check_guardrails.py`.
- `tests/test_check_guardrails.py:27-33` — `importlib` 로 로드하는 `lint` 픽스처, 이 파일의 회귀 테스트 전부.
- `tests/test_check_guardrails.py:723` — `import scripts.check_guardrails as lint`(규칙 (i) 테스트; `pyproject.toml` `pythonpath = ["."]` 덕에 네임스페이스 패키지로 import).
- `tests/test_check_guardrails.py:355` — `git show <base>:scripts/check_guardrails.py` 로 기준 브랜치의 면제 목록을 읽는다.
- `tests/test_pipeline_example_study.py:44-48` — `examples/` 는 규칙 (k) 밖이라 `_pipeline_problem` 을 직접 불러 예제를 검사한다.
- `tests/pipeline_mutations.toml` — 이 파일을 대상으로 한 변이 17개(`id = "lint-*"` 199-314행, `new-runner-reads-prices-without-end` 576행, `order-path-without-the-gate` 736행) + `ci.yml` 의 린트 단계를 빼는 변이(322행).
- `research/experiments/pead_gate.py:33` — 주석으로 `GATE_LOG_OVERRIDE` 와 맞춘다고 적는다.
- `src/swing_it/pipeline/gate.py:12`·`src/swing_it/pipeline/stages.py:1` — "이 린트가 읽는다"는 무의존 약속 주석.
- 문서: `CLAUDE.md:10`, `research/TEMPLATE.md:101`, `docs/alpha-research.md:292-315`, `docs/guide.md:34,85`, `docs/GUARDRAILS.md`(136·190·223·240·244·246행), `docs/PIPELINE.md:94-100,160-170`.

총 코드 호출자 5곳(CI 1, 테스트 파일 2, 변이 명세 1, 예제 테스트 1).

## 5. 함수별 심층 리뷰

### `_iter_py(root)` `:75-81`

`sorted(root.rglob("*.py"))` 에서 `p.relative_to(root).parts` 와 `_SKIP_DIRS` 의 교집합이 있으면 건너뛴다. 상대경로 판단은 의도된 설계다 — 절대경로로 보면 레포가 `.claude/…` 아래 놓였을 때 스캔이 통째로 빈다(`:77-78`, 회귀 테스트 `test_scan_is_not_silenced_by_an_ancestor_directory_name` 770행). `.claude/worktrees` 같은 레포 복사본은 건너뛴다(751행 테스트).

경계: `build/`·`dist/`·`.tox/`·`.mypy_cache/` 는 건너뛰지 않는다(`.py` 가 있으면 스캔된다). 레포 밖 `~/git/.harness-wt` 워크트리는 애초에 범위 밖이다. 심볼릭 링크 루프는 `rglob` 이 따라가지 않는다(파이썬 기본).

### (a) `check_src_no_research_import` `:84-92`

`src/swing_it` 의 각 줄에 `^\s*(?:import\s+research\b|from\s+research\b)` 를 댄다. 근거는 `research/TEMPLATE.md` 1단계 "src 는 research 를 import 하지 않는다"(`:7-8`).

- 잡는 것: `import research`, `import research.x as y`, `from research.signals import …`, 들여쓰기 안의 지연 import.
- 못 잡는 것: `importlib.import_module("research.x")`·`__import__`, 한 줄 다중 import `import os, research`, `sys.path` 조작 뒤 `import signals` 같은 우회. 반대로 여러 줄 문자열(독스트링) 안에서 줄 머리가 `from research` 로 시작하면 거짓 양성이다.
- 테스트: `test_rule_a_catches_research_import`(`tests/test_check_guardrails.py:645`) — `from research.signals import …` 주입 → 1건. 별도 거짓 양성 테스트는 없다.

### (b) `check_gates_have_verdict` `:95-110`

`EXPERIMENTS.glob("*_gate.py")`(비재귀)마다 `GATE_EXEMPT` 면 건너뛰고, 로그 폴더 이름을 `GATE_LOG_OVERRIDE` 또는 `_gate` 접미사 제거로 정한 뒤(`:102`) `research/logs/<폴더>/VERDICT.md` 가 없으면 위반이다.

- main 현황: `catalyst_flow_swing_gate`·`inst_flow_accel_gate`·`pead_concentrated_gate`·`pullback_prop_gate` 는 같은 이름 폴더에 VERDICT 가 있고, `pead_gate` 는 OVERRIDE 로 `pead_concentrated`, `prop_gate`·`survivorship_bias_gate` 는 면제다.
- 못 잡는 것: 하위 디렉터리의 `*_gate.py`, `_gate` 접미사가 없는 러너(그건 (h) 몫), 빈 VERDICT·다른 연구의 VERDICT(내용을 보지 않는다).
- 테스트: `test_rule_b_catches_gate_without_verdict`(657행) — VERDICT 없는 `orphan_gate.py` → 1건. EXEMPT·OVERRIDE 분기를 직접 시험하는 테스트는 없다(현 트리 통과 테스트가 간접으로만 덮는다).

### (c) `check_no_literal_verdict` `:113-128`

`research/experiments` 를 재귀로 돌며, 각 줄을 `#` 첫 출현에서 자르고(`:122`) `(?<![#])["'](PASS|FAIL|PASSED|FAILED)["']` 를 찾는다. 근거는 GUARDRAILS §8 리포터-not-판정기(`:11-12`).

- 대소문자 구분이라 원장 상태 `"pass"`·`"fail"` 은 걸리지 않는다(규칙 (k) 원장과 충돌 없음).
- `split("#", 1)` 은 문자열 안의 `#` 도 자른다. `label = f"#{n}"; v = "PASS"` 같은 줄은 `#` 뒤가 사라져 놓친다. 정규식의 `(?<![#])` 는 이미 `#` 이후를 잘라 냈으므로 효과가 없다.
- 따옴표로 **바로** 둘러싸인 단어만 잡는다. `"PASS (n=3)"`·`"✅ PASS"`·`"pass"` 는 통과한다. 반대로 독스트링 안 `"PASS"` 인용은 거짓 양성이다.
- 범위가 `research/experiments` 뿐이라 `research/paper`·`research/signals`·`scripts` 의 판정 문자열은 보지 않는다.
- 테스트: `test_rule_c_catches_literal_verdict`(668행, `verdict = "PASS"` → 1건), `test_rule_c_ignores_prose_in_comments`(676행, 거짓 양성 방지).

### (d) `check_no_raw_earnings_select` `:143-159`

레포 전체 `.py` 에서 `_EARNINGS_READ_EXEMPT`(`src/swing_it/storage.py`, `tests/test_earnings_asof.py` — 둘 다 실재)를 빼고, 줄 머리 `#` 줄을 건너뛴 뒤 `\bSELECT\b.*\bFROM\s+earnings\b`(대소문자 무시)를 찾는다. 근거: `earnings` 는 정정공시가 새 행으로 쌓이는 버전 표라 직접 SELECT 하면 `(code, period)` 당 행이 여럿이 된다(`:131-133`). 이는 CLAUDE.md 의 실적 as-of 함정(`avail_date` 미래 정보)과도 맞물린다 — 정문 `read_earnings`·`load_yoy_strict` 만이 as-of 를 건다.

- **한 줄에 `SELECT` 와 `FROM earnings` 가 같이 있어야** 잡힌다. 의도적 선택(산문 "from earnings drift" 거짓 양성 회피, `:134-135`)이지만, 여러 줄 SQL(`"SELECT code, eps\n FROM earnings"`, 삼중 따옴표 SQL)은 전부 놓친다. (g2) 주석이 "규칙 (g)의 한 줄 정규식이 놓치던 지점이 정확히 이것이었다"(`:261-262`)라고 같은 구멍을 인정했는데 (d)·(g)는 고쳐지지 않았다.
- `FROM public.earnings`·`FROM "earnings"`·`JOIN earnings`·f-string 표 이름(`FROM {T}`)도 놓친다. `.sql` 파일은 보지 않는다.
- `rel.startswith(".venv/")`(`:148`)는 `_SKIP_DIRS` 에 `.venv` 가 있어 중복이다.
- 린트 자신의 `:136` 정규식 원문은 `\bSELECT` 가 `bSELECT` 로 붙어 있어 우연히 자기 자신에 걸리지 않는다(면제 목록에 이 파일이 없다).
- **테스트: 위반을 주입하는 테스트가 없다.** `tests/test_check_guardrails.py` 어디에도 `check_no_raw_earnings_select` 호출이 없다(grep 확인). `test_repo_is_currently_clean`(41행)은 통과만 본다.

### (e) `check_gates_record_trials` `:186-216`

`research/experiments` 재귀, `GATE_EXEMPT` stem 제외. 파일을 `ast.parse` 하고(실패하면 위반 문장으로 보고, `:195-197`), 그 파일에 `def prop_gate`/`def gate_sim` 이 있으면 그 이름은 대상에서 뺀다(`:199-202`). 나머지 모든 `Call` 노드 중 `_called_name` 이 `prop_gate`/`gate_sim` 인데 `config` 키워드가 없으면 위반이다(`:203-215`). 2026-08-16 파일 단위 → 호출 지점 단위로 재작성한 이력이 `:167-173` 에 있다.

- `_called_name` 은 별칭을 풀지 않는다. `from prop_gate import prop_gate as pg; pg(...)`, `g = prop_gate; g(...)`, `functools.partial(prop_gate, …)` 는 놓친다. (k)의 `_Names` 를 재사용하면 닫히는 구멍이다.
- `config=None` 도 통과한다(키워드 존재만 본다).
- `prop_gate(**kw)` 는 `kw.arg is None` 이라 위반으로 잡힌다(보수적 거짓 양성).
- 같은 파일에 `def gate_sim` 이 있으면 그 파일의 **모든** `gate_sim` 호출이 면제된다(`defined_here` 가 파일 단위). `prop_swing_common.py` 처럼 하버스를 정의하는 파일 안의 다른 호출 지점까지 빠진다.
- 범위가 `research/experiments` 뿐이다. `research/paper`·`scripts` 의 `prop_gate` 호출은 보지 않는다.
- 테스트: 611행(두 번째 호출만 config 없음 → `:10` 지목), 622행(여러 줄 호출), 629행(거짓 양성 방지), 634행(하버스 정의 무시). 위반 주입 테스트가 있는 규칙이다.

### (f) `check_gates_use_shared_harness` `:225-238`

`*_gate.py`(비재귀, 면제 제외)의 **파일 전체 텍스트**에 `\bprop_gate\s*\(` 가 없으면 위반이다. 근거 GUARDRAILS §4 공백 6·7(`:219-221`).

- 주석·독스트링 안의 `prop_gate(` 언급도 "사용"으로 친다. 실제로 하버스를 부르지 않고 주석 한 줄로 통과할 수 있다. AST 로 `Call` 을 보면 닫힌다.
- `prop_gate` 를 불러도 그 결과를 쓰는지는 모른다.
- main 현황: `prop_gate(` 를 가진 게이트 파일 6개(`inst_flow_accel_gate`, `pead_gate`, `prop_gate`, `pullback_prop_gate`, `catalyst_flow_swing_gate`, `pead_concentrated_gate`), `survivorship_bias_gate` 는 면제.
- **테스트: 위반을 주입하는 테스트가 없다**(grep 확인).

### (g) `check_no_raw_price_select` `:272-288`

레포 전체 `.py`, `_PRICE_READ_EXEMPT`(`storage.py`, `price_adjust.py`, `tests/test_read_prices_guard.py`, `tests/test_price_adjust.py` — 넷 다 실재) 제외, 줄 머리 `#` 줄 제외 후 `\bSELECT\b.*\bFROM\s+(daily_bars_adjusted|daily_bars)\b`(대소문자 무시). 근거: 직접 SELECT 하면 유니버스를 좁히는 WHERE 가 조용히 들어가고 생존편향을 검증 스택이 못 잡는다(`:241-243`). 정문 `storage.read_prices` 는 폐지 종목 포함을 로딩 시점에 단언한다(GUARDRAILS §5 item 2).

- **표 이름 목록이 낡았다.** `daily_bars` 바로 뒤가 `\b` 라 `daily_bars_adj_v2`·`daily_bars_raw` 는 걸리지 않는다(`_` 는 단어 문자). 실제로 `research/experiments/smallcap_lib.py:19` 가 `V2 = "daily_bars_adj_v2"` 를 두고 `:526-530` 에서 `pd.read_sql_query(f"select … from {V2} …")` 로 가격을 직접 읽는다. 표 이름이 f-string 변수라 어떤 텍스트 정규식으로도 못 잡고, 리터럴이었어도 이 정규식은 놓친다. 이 코드는 `:533` 에서 폐지 종목(`source == "naver_adj"`) 포함을 손으로 단언해 의도는 지켰지만, 린트가 보장한 것은 아니다.
- (d)와 같은 한 줄 한계: 여러 줄 SQL, `JOIN daily_bars`, 스키마 접두, 인용 표 이름을 놓친다.
- 분봉 `minute_bars` 는 대상이 아니다(정문이 없으니 의도된 범위로 보인다 — 확인 필요).
- `tests/test_check_guardrails.py:751` 의 `test_scan_skips_nested_worktrees_but_still_catches_real_violations` 는 (g) 모양 위반 문자열을 픽스처로 만들지만 `_iter_py` 만 부르고 `check_no_raw_price_select` 는 부르지 않는다.
- **테스트: 위반을 주입해 이 규칙의 실패를 확인하는 테스트가 없다.**

### (g2) `check_no_survivor_only_join` `:291-309`

레포 전체 `.py`, `_JOIN_RULE_EXEMPT`(린트 자신과 그 테스트) 제외, 파일 전체 텍스트에 `\bFROM\s+supply_demand\b[\s\S]{0,200}?\bJOIN\s+stocks\b` 를 찾아 **첫 매치 하나**의 줄 번호를 보고한다. 근거: `stocks` 는 현재 상장 마스터라 INNER JOIN 만으로 폐지 종목이 빠진다(`:255-259`). CLAUDE.md 데이터 함정("`stocks` 의 업종·시장 구분은 현재 스냅샷", 폐지 종목은 `delisted_stocks`)과 같은 사실이다.

- 못 잡는 것: 순서가 뒤집힌 `FROM stocks s JOIN supply_demand sd`, 쉼표 암묵 조인 `FROM supply_demand sd, stocks s WHERE …`, 200자를 넘는 거리, 다른 표와 `stocks` 의 조인(`daily_bars JOIN stocks`), pandas `merge(stocks_df, how="inner")`.
- 거짓 양성: `LEFT JOIN stocks` 는 행을 떨구지 않는데도 `JOIN stocks` 부분 문자열로 걸린다.
- 파일 텍스트를 두 번 읽는다(`:299`, `:302`). 기능 문제는 아니다.
- 테스트: 697행(여러 줄 SQL 주입 → 1건, 메시지에 `delisted_stocks`), 706행(조인 없는 읽기 통과).

### (h) `check_verdicts_have_runner` `:975-997`

`research/logs/*/VERDICT.md` 마다 폴더 이름으로 `VERDICT_RUNNER` 를 찾아 `research/experiments/<러너>` 가 있으면 통과, 없거나 미등록이면 VERDICT 본문에 `"재현 불가 고지"` 문자열이 있어야 통과한다. (b)의 역방향(`:312-319`).

- main 현황: VERDICT 9개 중 8개가 등록·실재, `minervini_prop/VERDICT.md` 만 고지 문구 1회로 통과.
- 고지 판정이 **부분 문자열**이다. "재현 불가 고지 없음" 같은 문장도 통과시킨다. 제목 줄 등 위치 규약을 두면 닫힌다.
- 러너가 실재해도 그 러너가 그 VERDICT 를 만드는지는 보지 않는다(등록 맵을 믿는다). 러너 경로는 `EXPERIMENTS` 아래로 고정이라 `research/paper`·`scripts` 러너는 등록할 수 없다.
- `PREREG.md` 는 대상이 아니다. `research/logs/pead_optimizer/PREREG.md:5`·`ml_forecast/PREREG.md:5` 가 이 규칙을 피하려고 VERDICT 대신 PREREG 로 파일을 둔 사정을 적고 있다.
- **테스트: 위반을 주입하는 테스트가 없다**(grep 확인 — `orphan` 은 (b) 테스트의 파일명일 뿐이다).

### (k) 파이프라인 선언 — `check_pipeline_declared` `:798-821` 과 헬퍼

**범위 결정** (`:802-817`). `research/` 와 `scripts/` 를 `_iter_py` 로 돈다. `__init__.py` 와 두 면제 목록의 파일은 건너뛴다. `research/experiments/`·`research/paper/` 파일은 무조건(`always`), 그 밖은 `_touches_data`(데이터 읽기·백테스트 호출)가 있거나 `PIPELINE` 상수를 선언했을 때만 검사한다. 파싱 실패는 위반으로 보고한다(`:812-814`).

**`_Names`** `:512-554`. 파일 어디서든(`ast.walk`) `from m import a as b` 를 `imported[b] = (m, a)`, `import a.b as c` 를 `modules[c] = "a.b"`(별칭 없으면 첫 성분)로 모은다. 모듈 최상위 `x = y`(이름 → 이름)만 `assigned` 로 기록한다. `name(call)` 은 `Attribute` 면 속성 이름, `Name` 이면 재할당 → import 원래 이름 순으로 푼다. `is_pipeline_gate` 는 `Name` 이면 원래 이름이 `require_stage` 이고 모듈이 `swing_it.pipeline` 으로 시작해야 한다. `Attribute` 면 맨 왼쪽 이름의 모듈이 `swing_it` 으로 시작하기만 하면 된다(`:547-553`) — Name 분기보다 약하다(`swing_it.pipeline` 이 아닌 `swing_it` 하위 모듈의 `require_stage` 속성도 게이트로 친다. 실재하는 그런 함수가 없으면 런타임 `AttributeError` 라 실제 우회는 아니다).

**import 때 실행 판정** `_import_time` `:565-583`. 모듈 본문을 스택으로 돌며 함수 정의는 기본 인자·데코레이터만, 클래스는 데코레이터와 본문, `__name__` 비교 `if` 는 `orelse` 만, 그 밖 문장은 자식 노드를 펼치고 표현식은 내보낸다.

- `_is_main_guard`(`:557-562`)는 비교 연산자를 보지 않는다. `if __name__ != "__main__":` 의 본문은 import 때 **실행되는데** `_import_time` 은 그 본문을 건너뛴다. 진입점 판정(`:781`)은 첫 번째 `__name__` 비교 블록만 쓰므로, 정상 `==` 블록 뒤에 `if __name__ != "__main__": CACHE = read_prices(con, end=…)` 를 두면 import 때 데이터 접근이 잡히지 않는다. 의도적 회피에만 해당한다.
- 클래스 기반(`class C(make_base()):` 의 bases·keywords), 함수 인자 주석(`from __future__ import annotations` 없을 때 import 때 평가)은 보지 않는다.

**`_calls_in`** `:586-600`. 노드 안 호출을 내되 안쪽 `def` 본문은 빼고 기본 인자·데코레이터는 넣는다. `lambda` 는 기본 인자만 넣고 본문을 뺀다 — 람다 본문은 그 자리에서 실행되지 않으므로 맞다.

**`_default_arg_problem`** `:623-636`. 파일 안 **모든** `def`/`lambda`(`ast.walk`)의 기본 인자에서 대문자로 시작하지 않고 `_BEFORE_GATE_OK` 에 없는 호출을 금지한다. 중첩 함수의 기본 인자는 import 때가 아니라 바깥 함수가 불릴 때 평가되는데도 "import 때 돌아"라고 보고한다(보수적 거짓 양성).

**`_import_time_problem`** `:639-652`. 위 기본 인자 검사, 이어서 import 때 노드의 호출이 데이터 호출이거나 데이터에 닿는 지역 함수면 사유를 돌려준다. 지역 함수 추적은 최상위 `def` 만 따라간다(메서드·다른 모듈 함수는 안 따라감 — 문서화된 한계, `docs/PIPELINE.md:164-170`).

**`_is_gate_call`** `:660-668`. 문장이 `Expr`/`Assign`/`AnnAssign` 이고 값이 키워드 없는 게이트 호출이며, 인자가 정확히 `*PIPELINE` 또는 `PIPELINE[0], PIPELINE[1]` 이어야 한다. `root=` 같은 키워드를 넣으면 거부(원장 바꿔치기 방지, 테스트 205행).

**`_gate_comes_first`** `:679-709`. 진입점 문장을 앞에서부터 본다. 게이트 문장이면 `True`. 아니면 그 문장의 모든 호출을 보고, 지역 함수는 모아 두고(인자로 넘긴 지역 함수 이름 포함 — `fire.Fire(main)`), 지역이 아닌 호출이 `_before_gate_ok` 가 아니면 즉시 `False`. 모은 지역 함수를 재귀로 따라가 하나라도 `False` 면 `False`, 하나라도 `True` 면 `True`. 게이트 없이 끝나면 `None`. 조건문·`try` 안의 게이트는 `if`/`try` 문장의 호출로 펼쳐져 `require_stage` 가 허용 목록에 없으니 `False` 가 된다 — 조건부 게이트 금지가 의도대로 작동한다(테스트 203-205행).

- `_before_gate_ok`(`:671-676`)는 `asyncio.run` 과 `_BEFORE_GATE_OK`(인자 파싱·시각·로깅·형 변환 등) 그리고 이름에 `pars`·`_args$`·`^args$` 가 들어간 호출을 허용한다. 다른 모듈의 `parse_*` 함수가 데이터를 읽어도 통과한다(문서화된 한계 `docs/PIPELINE.md:165`, 테스트 328행). `pars` 는 `sparse`·`compare_parsed` 같은 이름에도 걸린다.
- `seen` 은 재귀 전체가 공유한다. 같은 지역 함수가 두 번째로 불릴 때는 다시 보지 않는다 — 첫 방문 결과가 `False` 였으면 이미 반환됐으므로 문제없다.

**`_pipeline_problem`** `:750-787`. 순서:

1. `PIPELINE_LIBRARY` 가 있으면 비어 있지 않은 문자열 리터럴이어야 하고(`:756`), `__name__` 비교(중첩 포함, `_has_main_guard` `:730`)나 import 때 지역 `main` 호출(`_library_runs_at_import` `:743`)이 있으면 거짓 선언이다. 통과하면 import 때 문제만 돌려준다(`:760`).
2. `PIPELINE` 이 없으면 위반(`:761-763`). 길이 2 튜플 리터럴이어야 하고(`:764`), study 는 `gate._STUDY`(`[a-z][a-z0-9_]*\Z`)에 맞아야 한다(`:767`).
3. 단계는 `_stage_literal`(이름이면 모듈 상수로 한 번 풀고, 상수 값 또는 `Attribute.attr`)을 `gate.Stage.parse` 에 넘긴다. `Stage.parse` 는 숫자·숫자 문자열·이름 문자열을 받는다. `_stage_literal` 이 `Foo.BACKTEST` 의 `Foo` 를 확인하지 않고, `True`·`9.7` 같은 상수도 `int()` 로 통과한다(실해는 작다).
4. 파일 안 백테스트 호출이 있는데 단계가 9(`BACKTEST`)보다 앞이면 위반(`:773-776`).
5. import 때 문제(`:777-778`).
6. `read_prices` 호출 중 `end` 키워드가 없는 것이 있으면 위반(`:779-780`). **값은 보지 않는다.** `storage.read_prices` 의 `end` 기본값 `None` 은 "옛 호출 그대로 표 전체(오염 구간 포함)"다(`src/swing_it/storage.py:461-462, 482-483`). 따라서 `read_prices(con, end=None)` 이나 argparse 기본값이 `None` 인 `end=args.end` 는 린트를 통과하면서 2026-09-14 이후 애프터마켓 오염 구간까지 읽는다. 위치 인자 `end` 는 시그니처상 키워드 전용이라 불가능하다. `**kw` 로 넘기면 위반으로 잡힌다(보수적).
7. 최상위 `__name__` 비교 블록 본문을 진입점으로 삼아(`:781`, 첫 블록만) 게이트가 먼저인지 본다(`:784`). `_has_main_guard` 는 `try`/`with` 안 블록도 보지만 진입점은 최상위만 찾으므로, `try:` 안에 진입점을 둔 러너는 "진입점이 없다"로 보고된다(보수적, 일관성 차이).

**`_touches_data`** `:794-795` 와 `_is_data_call` `:508-509` 의 차이. 범위 판정(`_touches_data`)은 `connect` 를 데이터 호출로 치지 않지만, 선언된 러너의 순서 판정(`_is_data_call`)은 친다. 따라서 `scripts/`·`research/signals/` 의 파일이 `connect()` 와 `cur.execute("SELECT …")` 만 쓰면 선언 요구 대상이 아니다. `docs/PIPELINE.md:167` 이 "커서로 직접 읽기"를 한계로 적었으니 문서화된 한계다. 다만 `_DATA_READS` 에는 정문 중 `read_periodic_filings`(`storage.py:442`, 2단계 표 `STAGE_FUNCTIONS` 에 등재)·`read_seam_sources`(`storage.py:504`)·`market_cap_asof(_bulk)`(`storage.py:795`, `storage.py:836`)와 신호 로더 `load_yoy_strict`(`features/earnings_asof.py:101`)가 없다. 이 함수만 부르는 러너 폴더 밖 파일은 선언 대상에서 빠진다.

**면제 목록** `:345-475`. "2026-11-02 에 있던 파일만, 줄어들기만 한다"(`:343`)를 `test_grandfather_lists_never_grow`(352행)가 기준 브랜치 린트의 같은 상수와 부분집합 비교로 지킨다. `PIPELINE_GRANDFATHER` 는 main 실재를 `test_grandfather_entries_on_main_exist`(379행)가 본다. `PIPELINE_GRANDFATHER_ELSEWHERE` 의 주석은 "main 밖에 있는 파일. 이 브랜치에 없는 것이 정상"(`:377`)인데, 그중 `ml_forecast_*.py` 10개(`:446-455`)는 이제 main 의 `research/experiments/` 에 실재한다. 기능은 같지만(이름이 일치하면 면제) 주석과 실재가 어긋나고, 실재 검사 테스트는 이 목록을 보지 않는다.

**테스트**: 128~389행에 걸쳐 수십 개 — 선언 누락(133·147행), 러너 폴더 밖 데이터 호출 8모양 × 3위치(165행), `end=` 요구(170행), 게이트 회피 12모양(214행), 게이트 전 데이터 14모양(241행), 거짓 라이브러리 8모양(255행), 가짜·삼킨 게이트 3모양(265행), 백테스트를 앞 단계로 선언(270행), 거짓 양성 방지 23모양(314행), 알려진 한계 5모양 고정(328행), 파싱 실패(332행), 면제 범위(336행), ML 접두 우회 불가(373행). 위반 주입이 가장 촘촘한 규칙이다. 다만 `end=None` 을 넣은 모양은 시험하지 않는다.

### (k) 원장 — `check_pipeline_ledgers` `:824-833`

`gate.verify(root=REPO)` 가 원장이 있는 모든 연구의 체인·행 규칙·최신 줄 증거 해시 문제를 문장으로 돌려준다(`src/swing_it/pipeline/gate.py:549-565`). 이어 `research/logs` 의 하위 폴더 중 `PIPELINE_LOGS_GRANDFATHER` 밖인데 `PIPELINE.jsonl` 이 없는 폴더를 위반으로 낸다. main 의 원장 보유 폴더는 `ml_forecast`·`pead_forward`·`pead_optimizer`·`smallcap`·`thinband` 다.

- 테스트: 새 폴더 원장 요구(389행), 증거 변조(409행), 원장 손편집(418행).

### (k) 덧붙이기 전용 — `check_pipeline_ledgers_append_only` `:836-866`

해시 체인은 끝 줄 잘라내기를 못 잡는다는 이유로(`:839`) 기준 ref(`PIPELINE_BASE_REF`, 기본 `origin/main`)의 `research/logs` 아래 `PIPELINE.jsonl` 마다, 현재 파일이 없으면 "사라졌다", 기준 바이트로 시작하지 않으면 "잘라내기·고치기"로 보고한다. git 저장소가 아니면 `[]`, 기준 ref 가 없으면 `CI` 환경변수가 있을 때만 실패한다.

- `_git("show", …)` 가 실패해도(반환 코드 미확인) `stdout == ""` 이라 `startswith("")` 가 참이 되어 조용히 통과한다(`:864`). `ls-tree` 가 목록을 줬는데 `show` 가 실패하는 경우는 드물지만 확인 없이 통과하는 경로다.
- `text=True` 는 로캘 인코딩으로 디코딩하고 현재 파일은 `utf-8` 로 읽는다. 비 UTF-8 로캘이면 한글 원장에서 거짓 양성이 난다(CI·이 머신은 UTF-8 이라 실해는 없다 — 확인 필요).
- `main` 에 직접 push 하면 기준이 곧 HEAD 라 비교가 공허하다. 규칙의 효력은 PR 에서만 있다(공개 레포는 "main via PR" 규칙셋으로 직접 push 를 막는다).
- 테스트: 454·461·471·478·487·497행 — 정상·덧붙임 통과, 잘라내기·삭제·고쳐 쓴 뒤 덧붙이기 잡음, CI 에서만 기준 부재 실패, 비저장소 통과.

### (l) `check_order_path_gated` `:898-919` · `_order_use` `:876-895`

`src`·`research`·`scripts`·`examples` 의 `.py` 에서 파일 이름이 `check_guardrails.py` 인 것은 빼고(`:906`, 경로가 아니라 basename), `_ORDER_HINT` 정규식(주문 모듈 접두·`kt1000\d`·주문 함수 이름)으로 선필터한 뒤 파싱한다. 파싱 실패는 조용히 건너뛴다(`:913-914`, "(k)가 말한다"는 주석은 `research`·`scripts` 에만 맞고 `src`·`examples` 의 문법 오류 파일은 어떤 규칙도 보고하지 않는다 — ruff·pytest 가 잡을 것이다). `_order_use` 는 주문 모듈 import, 독스트링이 아닌 문자열 상수의 `kt1000\d`, 별칭을 푼 주문 함수 호출 중 첫 근거를 낸다. 근거가 있는데 파일 안 어느 호출도 `require_execution_approval` 로 풀리지 않으면 위반이다(`:917`).

- 게이트 판정이 **이름만** 본다. (k)의 `is_pipeline_gate` 처럼 모듈 출처(`swing_it.pipeline`)를 확인하지 않으므로, 파일 안에 `def require_execution_approval(*a, **k): pass` 를 두고 부르면 통과한다. 호출 위치·순서(주문보다 먼저인지, 같은 함수 안인지)도 보지 않는다 — 죽은 코드 안 한 번의 호출로 충분하다.
- `_ORDER_HINT` 선필터는 쪼갠 문자열(`"kt100" + "00"`)·동적 호출을 못 본다(`:909` 주석에 인정).
- main 에는 주문 경로가 없다(`docs/PIPELINE.md:85`). fcs 를 머지하면 이 규칙이 빨개진다고 문서가 예고한다.
- 테스트: 98행(6가지 주문 모양 주입 → 1건, 게이트 추가 → 0건), 110행(별칭), 122행(독스트링·주석 무시). 가짜 지역 게이트 모양은 시험하지 않는다.

### (i) `check_commit_identity` `:927-972`

`git config --get user.email` 이 비면 `[]`. 아니면 `git log -30 --format=%h %ae %ce` 의 author·committer 가 설정 주소이거나 `noreply@github.com`·`*@users.noreply.github.com` 이어야 한다.

- CI 에서 `actions/checkout` 은 `user.email` 을 설정하지 않으므로(확인 필요) 이 규칙은 CI 에서 항상 `[]` 를 돌려주는 무동작이다. 실제 CI 강제는 별도 워크플로 `.github/workflows/commit-identity.yml` 의 허용 목록이 한다. 이 규칙은 로컬 실행(`pytest` 의 `test_repo_is_currently_clean`, pre-push)에서만 의미가 있다.
- 로컬에서는 최근 30커밋 전부를 현재 설정과 비교하므로, 설정 주소를 바꾸면 과거 커밋 때문에 실패한다.
- `if True:`(`:966`)는 죽은 조건문이다.
- 공백이 든 이메일은 `len(parts) != 3` 으로 조용히 건너뛴다(`:960-962`).
- 테스트: 716행(다른 주소 커밋 주입 → 잡음), 779행(GitHub 머지 주소 허용·사내 주소 여전히 잡음). 둘 다 `core.hooksPath` 를 비워 전역 훅을 피한다.

### (j) `check_ml_forecast_sources` `:1009-1024`

`research/experiments/ml_forecast_*.py`(main 에 10개 실재)의 줄 머리 `#` 이 아닌 줄에서 `_ML_FORBIDDEN`(`credit_balance`·`short_selling`·`program_trading`·`supply_demand`·`read_supply_demand`·`INSTITUTION_DETAIL_COLS`·`fnnc_invt`·`insrnc`·`invtrt`)을 찾는다. 근거: 이 원천들은 폐지 종목 정의가 갈려 결측이 미래 폐지와 상관된다(`:1001-1003`, CLAUDE.md "폐지 종목은 기관·외국인만 있고 나머지는 NULL").

- 범위가 파일명 접두로 고정이다(`:1000` 이 스스로 밝힘). 같은 원천을 읽는 다른 이름 로더, 동적 SQL, 독스트링 안 언급(거짓 양성)이 한계다.
- 테스트: 847행(7가지 금지 원천 주입), 852행(다른 이름·주석 줄·허용 원천).

### `main()` `:1027-1053`

15개 검사를 순서대로 부르고 합친다. 검사 하나가 예외를 던지면(비 UTF-8 파일의 `UnicodeDecodeError`, `_load_gate` 의 `ImportError`) 나머지는 돌지 않고 트레이스백으로 끝난다 — 종료 코드는 0 이 아니라 CI 는 빨개지므로 "조용한 통과"는 아니다.

- 모듈 독스트링(`:2-30`)은 "세 가지 구조적 경계"라고 시작하지만 12개 규칙을 나열하고, (i)는 없고, (l)이 (j)보다 앞에, (k)가 문단 뒤에 놓여 있다. 정본 목록 역할을 못 한다.
- `test_main_is_wired_to_the_pipeline_rules`(504행)는 (k) 세 함수가 `main` 에 연결됐는지만 본다. (a)~(j)·(l)의 연결은 `test_repo_is_currently_clean` 의 통과로만 덮인다 — 어느 줄을 `main` 에서 빼도 그 테스트는 초록이다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | High | `scripts/check_guardrails.py:143`, `:225`, `:272`, `:975` | 규칙 (d)(f)(g)(h)에 위반을 주입하는 테스트가 없다. `tests/test_check_guardrails.py` 에 해당 함수 호출이 전혀 없고(grep), 변이 명세에도 없다. GUARDRAILS §4 공백 5 의 교훈·CLAUDE.md 규칙·`docs/alpha-research.md:311`("각 규칙에 위반을 주입해")과 어긋난다. 정규식 오타 하나로 규칙이 죽어도 CI 는 초록이다 | 규칙마다 주입 테스트 1개 + 거짓 양성 1개를 추가하고, `tests/pipeline_mutations.toml` 에 각 정규식을 무력화하는 변이를 넣는다 |
| 2 | Medium | `scripts/check_guardrails.py:244` | (g)의 표 이름이 `daily_bars|daily_bars_adjusted` 뿐이라 `daily_bars_adj_v2`·`daily_bars_raw` 직접 SELECT 를 못 잡는다. `research/experiments/smallcap_lib.py:526-530` 이 `daily_bars_adj_v2` 를 정문 없이 읽는다(폐지 포함은 `:533` 에서 손으로 단언) | 표 이름을 `daily_bars\w*` 로 넓히고, f-string 표 이름은 별도 규칙(정문 밖 `read_sql*` 에 가격 표 상수 사용)으로 다룬다 |
| 3 | Medium | `scripts/check_guardrails.py:779` | (k)가 `read_prices` 의 `end` 키워드 **존재**만 본다. `end=None`·`end=args.end`(기본 `None`)는 통과하면서 `storage.py:482` 정책상 오염 구간(2026-09-14~)을 포함한 표 전체를 읽는다 | `end` 값이 `None` 상수면 위반으로 하고, 러너 안에서는 `read_prices` 쪽에서 `None` 을 거부하는 선택지를 검토한다 |
| 4 | Medium | `scripts/check_guardrails.py:136`, `:244` | (d)(g)는 `SELECT` 와 `FROM <표>` 가 한 줄에 있어야 잡는다. 여러 줄 SQL·`JOIN <표>`·스키마 접두를 놓친다. (g2) 주석(`:261-262`)이 같은 구멍을 인정했지만 (d)(g)는 그대로다 | (g2)처럼 파일 전체에 `\bFROM\s+…` 또는 `\bJOIN\s+…` 를 찾되 문자열 상수(AST `Constant`) 안으로 한정해 산문 거짓 양성을 피한다 |
| 5 | Medium | `scripts/check_guardrails.py:917` | (l)이 `require_execution_approval` 를 이름만으로 판정한다. 같은 이름의 지역 함수·다른 모듈 함수도 게이트로 치고, 호출 위치·순서를 보지 않는다. (k)의 `is_pipeline_gate`(`:541-554`)보다 약하다. 실주문 경로의 마지막 기계 검사다 | `names.is_pipeline_gate` 와 같은 출처 확인을 쓰고, 주문 호출이 있는 함수 안에서 게이트가 먼저인지 본다 |
| 6 | Low | `scripts/check_guardrails.py:263-265` | (g2)는 `FROM supply_demand … JOIN stocks` 한 방향·200자 안만 잡는다. `FROM stocks JOIN supply_demand`·쉼표 조인·다른 표와 `stocks` 조인을 놓치고, `LEFT JOIN stocks` 는 거짓 양성이다 | 양방향 패턴 추가, `LEFT` 제외 |
| 7 | Low | `scripts/check_guardrails.py:954-956`, `:966` | (i)는 `user.email` 이 없으면 무동작이라 CI(`actions/checkout`)에서는 사실상 꺼져 있다(확인 필요). 실제 강제는 `commit-identity.yml`. `if True:` 는 죽은 코드다 | 독스트링에 "로컬 전용, CI 강제는 commit-identity.yml" 을 적고 `if True:` 를 지운다 |
| 8 | Low | `scripts/check_guardrails.py:122`, `:67` | (c)가 `#` 첫 출현에서 줄을 자르므로 문자열 안 `#` 뒤의 판정 리터럴을 놓친다. `"PASS (n=3)"` 처럼 다른 글자가 붙으면 못 잡는다. 범위가 `research/experiments` 뿐이다. `(?<![#])` 는 효과가 없다 | `tokenize` 로 주석만 제거하고, 문자열 상수가 `PASS|FAIL` 로 **시작**하는지 본다 |
| 9 | Low | `scripts/check_guardrails.py:222`, `:231` | (f)가 파일 텍스트 정규식이라 주석·독스트링의 `prop_gate(` 언급으로 통과한다 | AST `Call` 로 판정한다(`_Names.name`) |
| 10 | Low | `scripts/check_guardrails.py:985` | (h)의 재현 불가 고지를 부분 문자열로 본다("재현 불가 고지 없음"도 통과) | 줄 머리 마커(예 `> **재현 불가 고지.**`)로 위치를 고정한다 |
| 11 | Low | `scripts/check_guardrails.py:189`, `:199-202`, `:209` | (e)가 별칭(`as pg`, `g = prop_gate`, `partial`)을 풀지 않고, `config=None` 을 통과시키며, 하버스를 정의한 파일의 같은 이름 호출을 전부 면제한다. 범위가 `research/experiments` 뿐이다 | `_Names` 재사용, `config=None` 상수 거부 |
| 12 | Low | `scripts/check_guardrails.py:557-562`, `:577-578` | `_is_main_guard` 가 비교 연산자를 보지 않아 `if __name__ != "__main__":` 본문(import 때 실행)을 import 때 검사에서 뺀다. 두 번째 가드 블록에 둔 데이터 읽기가 잡히지 않는다 | `ops` 가 `Eq` 이고 상대가 `"__main__"` 인 경우만 가드로 친다 |
| 13 | Low | `scripts/check_guardrails.py:478-481`, `:794-795` | 범위 판정 `_touches_data` 에 `connect`·`read_periodic_filings`·`read_seam_sources`·`market_cap_asof(_bulk)`·`load_yoy_strict` 가 없다. 러너 폴더 밖 파일이 이것만 쓰면 선언 대상이 아니다(커서 직접 읽기는 `docs/PIPELINE.md:167` 에 문서화) | `_DATA_READS` 를 `stages.STAGE_FUNCTIONS` 의 DATA·ALPHA 심볼에서 만든다 |
| 14 | Low | `scripts/check_guardrails.py:864` | `git show` 실패 시 빈 stdout 과 `startswith("")` 로 조용히 통과한다. `text=True` 로캘 디코딩과 `utf-8` 읽기가 다르다 | 반환 코드를 확인하고 바이트로 비교한다 |
| 15 | Low | `scripts/check_guardrails.py:628-635` | `_default_arg_problem` 이 중첩 함수의 기본 인자(import 때 실행 안 됨)까지 "import 때"로 막는다(보수적 거짓 양성) | 최상위·클래스 본문 함수만 본다(`_import_time` 과 같은 범위) |
| 16 | Info | `scripts/check_guardrails.py:377`, `:444-455` | `PIPELINE_GRANDFATHER_ELSEWHERE` 주석은 "main 밖 파일"인데 `ml_forecast_*.py` 10개가 main 에 실재한다. 실재 검사 테스트(379행)는 이 목록을 안 본다 | 주석 정정 또는 main 실재분을 `PIPELINE_GRANDFATHER` 로 옮기는 정리(부분집합 테스트가 목록 간 이동을 막으니 테스트도 함께) |
| 17 | Info | `scripts/check_guardrails.py:2-30` | 독스트링이 "세 가지"로 시작하고 (i)가 없으며 (l)(j)(k) 순서가 뒤섞였다 | 위 §1 표 같은 정본 목록으로 바꾼다 |
| 18 | Info | `scripts/check_guardrails.py:906`, `:913-914` | (l)이 basename `check_guardrails.py` 를 어디서든 건너뛰고, `src`·`examples` 의 파싱 실패를 아무 규칙도 보고하지 않는다 | 경로로 비교, 파싱 실패 보고 |
| 19 | Info | `scripts/check_guardrails.py:148`, `:277`, `:297`, `:299-302` | `.venv/` 접두 검사는 `_SKIP_DIRS` 와 중복, (g2)는 파일을 두 번 읽는다 | 정리 |
| 20 | Info | `tests/test_check_guardrails.py:504` | `main` 연결 테스트가 (k)만 덮는다. (a)~(j)·(l) 중 어느 줄을 `main` 에서 빼도 초록이다 | 규칙마다 주입 후 `main() == 1` 을 보는 매개변수화 테스트 |

## 7. 테스트 커버리지

직접 시험: `tests/test_check_guardrails.py`(856줄), 간접: `tests/test_pipeline_example_study.py:42-48`(예제 파일에 `_pipeline_problem` 직접 적용), `tests/test_pipeline_gate.py:921-926`(게이트 무의존 — 이 린트가 패키지 설치 없이 도는 전제), 변이: `tests/pipeline_mutations.toml` 의 이 파일 대상 17개 + `ci.yml` 대상 4개(CI `pipeline-mutations` 잡).

규칙별 위반 주입 테스트(GUARDRAILS §4 공백 5 의 기준):

| 규칙 | 위반 주입 테스트(`tests/test_check_guardrails.py` 줄) | 거짓 양성 방지 | 변이 |
|---|---|---|---|
| (a) | 645 | 없음 | 없음 |
| (b) | 657 | 없음(EXEMPT·OVERRIDE 분기 미시험) | 없음 |
| (c) | 668 | 676 | 없음 |
| **(d)** | **없음** | 없음 | 없음 |
| (e) | 611, 622 | 629, 634 | 없음 |
| **(f)** | **없음** | 없음 | 없음 |
| **(g)** | **없음**(751행은 `_iter_py` 만 시험) | 없음 | 없음 |
| (g2) | 697 | 706 | 없음 |
| **(h)** | **없음** | 없음 | 없음 |
| (i) | 716, 779 | 779 | 없음 |
| (j) | 847 | 852 | 없음 |
| (k) 선언 | 133, 147, 165, 170, 214, 241, 255, 265, 270, 332, 336, 373 | 128, 181, 186, 314, 328(한계 고정) | 10개(`lint-*` 중 선언 관련 9개 + `new-runner-reads-prices-without-end`) |
| (k) 원장 | 389, 409, 418 | 389 | `lint-ledgers-not-in-main`, `lint-new-logs-folder-free`, `lint-logs-grandfather-grows` |
| (k) 덧붙이기 | 461, 471, 478, 487 | 454, 497 | `lint-truncation-unchecked`, `lint-missing-base-passes-in-ci`, `lint-append-only-not-in-main` |
| (l) | 98, 110 | 98(게이트 추가 후 0건), 122 | `order-path-without-the-gate` |
| 면제 목록 | 352, 366, 379, 384 | — | `lint-grandfather-grows` |
| CI 연결 | 524, 541, 548, 554 | — | `ci-*` 4개 |
| `_iter_py` | 751, 770 | — | 없음 |

덮지 않는 경로:

- (d)(f)(g)(h) 규칙 전체(위반·통과 모두 `test_repo_is_currently_clean` 의 현 트리 통과로만 덮인다).
- (b)의 `GATE_EXEMPT`·`GATE_LOG_OVERRIDE` 분기, (e)의 별칭·`config=None`, (l)의 가짜 지역 게이트, (k)의 `end=None`, `if __name__ != "__main__"` 가드, (g2)의 역방향 조인.
- `main()` 의 (a)~(j)·(l) 연결.
- 비 UTF-8 파일, `git show` 실패 경로.
