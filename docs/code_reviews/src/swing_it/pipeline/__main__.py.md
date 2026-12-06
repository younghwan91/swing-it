# `src/swing_it/pipeline/__main__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 121줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`python -m swing_it.pipeline status|record|verify` CLI 다(docstring 1행). 사람이 단계 사건을 원장에 적고(`record`), 상태를 보고
(`status`), 체인과 증거 해시를 재검사한다(`verify`). 원장에 줄을 쓰는 경로는 사실상 이 CLI 하나다. src·research 안에서
`record_stage` 를 부르는 코드는 없다(grep). `docs/PIPELINE.md:128-137` 이 사용법이다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `main` | 함수 | `(argv: list[str]\|None=None) → int`(종료 코드 0/1) | `SystemExit`(argparse 오류는 2). `StageGateError` 가 아닌 예외는 그대로 전파 | 82–117 |

하위 명령과 인자(85–110):
- `status [study] [--root]`
- `record study stage {pass,fail,skip} [--evidence …] [--reviewer] [--reason] [--data-fingerprint] [--approval-date] [--approval-quote] [--approval-expires] [--approval-max-krw:int] [--approval-basket] [--forward-evidence] [--root]`
- `verify [study] [--root]`

비공개 헬퍼:
- `_print_status(study, root)` (15–24) — 단계별 한 줄을 출력한다. 첫 blocker 를 `[n단계에서 막힘]` 으로 표시한다.
- `_status(args)` (27–35) — 연구 하나 또는 원장이 있는 모든 연구.
- `_refuse_other_repo(args)` (38–50) — 지금 폴더의 git 최상위가 원장을 적을 레포와 다르면 `RecordRejected`.
- `_record(args)` (53–68) — 승인 인자를 dict 로 묶고 `gate.record_stage` 를 부른다. 어디에 적었는지 출력한다.
- `_verify(args)` (71–79) — 문제 줄을 출력하고, 문제가 있으면 1 을 돌려준다.

## 3. 데이터 흐름

- 입력: 명령행 인자, 지금 폴더(`git rev-parse --show-toplevel`, 44행), 원장과 증거 파일(`gate` 경유).
- 처리:
  - `record`: `_refuse_other_repo` → 승인 플래그 가운데 `--approval-date` 나 `--approval-quote` 가 하나라도 있으면 4개 키
    dict(`date`, `quote`, `expires`, `max_amount_krw`)와 선택 `basket_hash` 를 만든다(56–59) → `gate.record_stage(...)` → 출력.
  - `status`: `gate.study_states` → 줄마다 `ts[:10]`, 상태, `why` 또는 사유, 첫 blocker.
  - `verify`: `gate.verify` → 문장 출력 → 0/1.
- 출력: stdout 텍스트, 종료 코드. `record` 만 부수효과(원장 한 줄 append)가 있고, 그것은 `gate.record_stage` 가 한다.
- 오류 처리: `StageGateError`(와 하위 `RecordRejected`·`LedgerCorrupt`)는 stderr 에 출력하고 1 을 돌려준다(113–117).

```
argv ──argparse──▶ status ──▶ gate.study_states ──▶ stdout
                 ├▶ record ──▶ _refuse_other_repo(git toplevel == 원장 레포?) ──▶ gate.record_stage ──▶ PIPELINE.jsonl +1줄
                 └▶ verify ──▶ gate.verify ──▶ stdout, exit 0/1
```

## 4. 의존 관계

- import: `argparse`, `subprocess`, `sys`, `pathlib.Path`, `swing_it.pipeline.gate`(10), `gate.RecordRejected`·`StageGateError`(11),
  `stages.Stage`(12). 비공개 `gate._root`(17, 42)와 `gate._blockers`(22)도 쓴다.
- 쓰는 곳: `python -m swing_it.pipeline …`(사람, `docs/PIPELINE.md:131-136`, `examples/pipeline_rank_book.py:8` docstring).
  시험은 `tests/test_pipeline_gate.py:28`(`from swing_it.pipeline.__main__ import main as cli`), `:916`(서브프로세스 실행).

## 5. 함수별 심층 리뷰

### `_print_status` (15–24)
- `ledger_path(...).relative_to(_root(root))` 를 출력한다(17). `--root` 가 상대경로여도 같은 기준으로 만들어지므로 `relative_to` 는
  실패하지 않는다.
- 원장이 없는 연구 이름을 주면 `read_events` 가 `[]` 를 돌려 11단계가 모두 `pending` 으로 출력된다. "원장이 없다"는 말은 없다
  (Info. `_status` 의 "원장이 없다."는 연구 목록 자체가 빌 때만 나온다, 29–30).
- 막힘 표시는 가장 앞의 blocker 하나만 보인다(23).

### `_status` (27–35)
`args.study` 가 없으면 `gate.list_studies` 의 연구를 모두 출력한다. 이름 규칙을 어긴 폴더가 있으면 `_print_status` 안에서
`StageGateError` 가 나고, `main` 이 잡아 종료 코드 1 로 끝난다. 나머지 연구는 출력되지 않는다.

### `_refuse_other_repo` (38–50)
docstring(39)의 이유는 이렇다. 편집 설치된 패키지는 **다른 워크트리**의 원장에 조용히 적는다. 이 레포는 `~/git/swing-it`(main 운영
체크아웃)과 `~/git/.harness-wt/…` 워크트리가 공존한다. 그래서 실제로 일어날 수 있는 위험이다.
- `--root` 를 주면 검사하지 않는다(40–41).
- git 실행이 실패하거나(OSError·타임아웃) 지금 폴더가 git 레포가 아니면 **조용히 통과한다**(45–46, 48 의 `returncode == 0` 조건).
  그때는 `gate._repo_root()`(패키지 위치 기준)에 적는다. 비편집 설치라면 그 경로는 `site-packages` 의 부모다(`gate.py:125-126`). (Low)
- `status`·`verify` 에는 이 검사가 없다(Info). 다른 워크트리의 원장을 보여 주는 것은 쓰기가 아니라서 해가 작다. 그래도 사용자가
  "지금 워크트리의 상태"로 오해할 수 있다. `_print_status` 가 원장 경로를 출력하므로(17) 단서는 남는다.

### `_record` (53–68)
- 승인 dict 는 날짜나 인용문 중 하나만 있어도 만든다. 나머지 키가 `None` 이어도 `gate._approval_problem` 이 거부 사유를 정확히
  말한다(`tests/test_pipeline_gate.py:865`).
- 승인 플래그를 10단계가 아닌 단계에 주면 `gate._event_problems` 가 "10단계 전용"으로 거부한다.
- `--evidence` 는 `nargs="*"` 다. 위치 인자(`study stage status`)를 먼저 쓰는 문서 예시대로라면 모호성이 없다.

### `_verify` (71–79)
문제가 있으면 안내 문장과 함께 1 을 돌려준다. `gate.verify` 가 `StageGateError` 를 던지는 경우(`gate.py.md` 발견 4)는 `main` 이 잡아
1 로 끝난다. 다만 다른 연구들의 검사 결과는 출력되지 않는다.

### `main` (82–117)
`argparse` 하위 명령에 `required=True` 를 걸었다. `common` 부모 파서로 `--root` 를 공유한다. `StageGateError` 가 아닌 예외(예:
검증 문서 `UnicodeDecodeError`, `gate.py.md` 발견 7)는 트레이스백으로 끝난다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/pipeline/__main__.py:43-48` | 지금 폴더가 git 레포가 아니거나 git 실행이 실패하면 다른 레포 검사가 조용히 꺼진다. 패키지 위치 기준 루트에 기록된다 | 확인할 수 없으면 `--root` 를 요구하며 거부 |
| 2 | Info | `src/swing_it/pipeline/__main__.py:27-35,71-79` | `status`·`verify` 는 다른 레포 검사를 하지 않는다 | 경로 출력으로 충분하면 그대로 둔다 |
| 3 | Info | `src/swing_it/pipeline/__main__.py:15-24` | 원장이 없는 연구도 11단계 `pending` 으로만 보이고 "원장 없음"이라는 표시가 없다 | 원장 부재를 한 줄 표시 |

## 7. 테스트 커버리지

- `tests/test_pipeline_gate.py`:
  - `test_cli_record_status_verify_roundtrip`(838), `test_cli_verify_fails_on_tampered_evidence`(850).
  - `test_cli_rejected_record_exits_nonzero_and_writes_nothing`(859), `test_cli_execution_needs_both_approval_flags`(865).
  - `test_cli_status_marks_blocked_stages`(879), `test_cli_record_says_where_it_wrote`(890).
  - `test_cli_record_refuses_when_cwd_is_another_repo`(897), `test_module_entry_point_runs_in_the_real_repo`(914).
- 덮지 않는 경로: git 밖에서 `record`(발견 1), `status` 에 이름 위반 폴더가 섞인 경우.
