# `src/swing_it/pipeline/gate.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 565줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파이프라인 11단계(`stages.Stage`)의 **순서 게이트**다. 연구(study)마다 덧붙이기 전용 원장
`research/logs/<study>/PIPELINE.jsonl` 을 두고, 한 줄에 단계 사건 하나(pass·fail·skip)를 적는다. 러너는 데이터를 읽기 전에
`require_stage(*PIPELINE)` 을 불러 앞 단계가 모두 pass·skip 인지 확인받는다(모듈 docstring 1–13행).

- 모듈 docstring 8–9행: 원장은 해시 체인(`sha`·`prev`)이고 읽을 때 행 규칙을 다시 검사하며, 손상은 건너뛰지 않고 막는다.
  "`TRIALS.jsonl` 처럼 손상 줄을 무시하면 fail 한 줄이 사라져 게이트가 열린다" — 다중검정 원장(`diagnostics.trials`)과 정반대 정책을
  일부러 택했다.
- 11행: "게이트는 판정기가 아니다(GUARDRAILS §8)". 기록의 순서와 증거 파일 해시만 보고 내용은 읽지 않는다.
- 12행: 표준 라이브러리만 쓴다. `scripts/check_guardrails.py` 가 패키지 설치 없이 `src` 를 `sys.path` 에 넣어 이 모듈을 직접
  import 하기 때문이다(`scripts/check_guardrails.py:494-501`).
- 규칙의 산문 정본은 `docs/PIPELINE.md` "게이트 규칙" 절(66–100행), 설계 결정 기록은 `docs/superpowers/specs/2026-11-02-pipeline-gate.md`.

10단계(주문 실행)는 `require_stage` 만으로는 열리지 않는다. 주문 경로는 `require_execution_approval` 을 불러 10단계 자체의 pass(사용자
승인·만료·금액 상한·바구니 해시)를 확인받는다(435–455행). main 에는 주문 경로가 없다(`docs/PIPELINE.md:85`).

## 2. 공개 API

`__all__`(28–51행)에 든 이름과, 밑줄 없이 모듈 수준에 있는 상수를 모두 적는다.

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `LEDGER_NAME` | 상수 `str` | `"PIPELINE.jsonl"` | — | 53 |
| `STATUSES` | 상수 `tuple[str]` | `("pass","fail","skip")` — `__all__` 밖이지만 `__main__.py:130` 이 `choices` 로 쓴다 | — | 54 |
| `OPEN_STATUSES` | 상수 `tuple[str]` | `("pass","skip")` — 뒤를 여는 상태(`__all__` 밖) | — | 55 |
| `RESULT_STAGES` | `frozenset[Stage]` | {4, 5, 9} — pass 에 검증 문서 필수 | — | 57 |
| `NOT_SKIPPABLE` | `frozenset[Stage]` | {1, 2, 3, 8, 9} — skip 금지 | — | 59 |
| `MONITORING_MAY_PRECEDE` | `frozenset[Stage]` | {9, 10} — 11단계는 이 둘이 pending 이어도 열린다 | — | 61 |
| `BACKFILL_CUTOFF` | 상수 `str` | `"2026-11-02"` | — | 63 |
| `APPROVAL_MAX_AGE_DAYS` | 상수 `int` | 14 — 승인일에서 기록일까지 최대 일수 | — | 65 |
| `APPROVAL_MAX_TERM_DAYS` | 상수 `int` | 92 — 승인일에서 만료일까지 최대 일수 | — | 67 |
| `StageGateError` | 예외 클래스(`RuntimeError`) | `(message: str, blockers: Iterable[StageState]=())`, 속성 `blockers: tuple` | — | 90–95 |
| `RecordRejected` | 예외 클래스(`StageGateError`) | 기록 거부 | — | 98–99 |
| `LedgerCorrupt` | 예외 클래스(`StageGateError`) | 원장 손상 | — | 102–103 |
| `StageState` | frozen dataclass | `stage: Stage, status: str, event: dict\|None=None, why: tuple[str,...]=()`; `open` 프로퍼티, `describe() → str` | — | 106–122 |
| `ledger_path` | 함수 | `(study: str, *, root: Path\|str\|None=None) → Path` | `StageGateError`(연구 이름 위반) | 147–149 |
| `list_studies` | 함수 | `(*, root=None) → list[str]` — `research/logs/*/PIPELINE.jsonl` 의 부모 폴더 이름, 정렬 | — | 152–154 |
| `sha256_text` | 함수 | `(text: str) → str`(hex) | — | 157–158 |
| `sha256_file` | 함수 | `(path: Path) → str`(hex) | `OSError` | 161–162 |
| `event_sha` | 함수 | `(ev: dict) → str` — `sha` 키를 뺀 `json.dumps(sort_keys, ensure_ascii=False)` 의 sha256 | `TypeError`(JSON 불가 값) | 165–168 |
| `read_events` | 함수 | `(study: str, *, root=None) → list[dict]` | `LedgerCorrupt`, `StageGateError` | 368–405 |
| `study_states` | 함수 | `(study: str, *, root=None) → list[StageState]`(1~11 순) | `LedgerCorrupt`, `StageGateError` | 408–410 |
| `require_stage` | 함수 | `(study: str, stage: Stage\|int\|str, *, root=None) → list[StageState]` | `StageGateError`(blockers 포함), `LedgerCorrupt` | 416–432 |
| `require_execution_approval` | 함수 | `(study: str, *, amount_krw: float, basket_hash: str\|None=None, root=None) → dict`(승인 기록 사본) | `StageGateError` | 435–455 |
| `record_stage` | 함수 | `(study, stage, status: str, *, evidence: Iterable[str]=(), reviewer: str\|None=None, reason: str="", data_fingerprint: str\|None=None, approval: dict\|None=None, forward_evidence: str\|None=None, root=None) → dict`(적은 줄) | `RecordRejected`, `LedgerCorrupt`, `StageGateError` | 476–546 |
| `verify` | 함수 | `(study: str\|None=None, *, root=None) → list[str]`(문제 문장, 비면 정상) | `StageGateError`(연구 이름 위반은 잡지 않음, §5 참고) | 549–565 |

비공개 헬퍼:

- `_STUDY`·`_VERIFIED_DOC`·`_REVIEW_MARK`·`_ISO_DAY`·`_KST` (69–73) — 연구 이름, 검증 문서 이름, 리뷰 흔적, ISO 날짜 정규식, KST 시간대.
- `_now()` (76–77) — KST 현재 시각. 테스트가 바꿔 끼우는 지점.
- `_strict_day(value)` (80–87) — `YYYY-MM-DD` 문자열만 `date` 로, 나머지는 `None`.
- `_repo_root()` (125–126), `_root(root)` (129–131) — 레포 루트(이 파일 기준 `parents[3]`).
- `_check_study(study)` (134–137), `_parse_stage(stage, exc=)` (140–144).
- `_approval_problem(approval)` (174–197), `_approval_timing_problem(ev, events)` (200–211), `_backfill_problem(backfill, stage, written)` (214–226).
- `_shape_problems(ev)` (229–239), `_event_problems(ev)` (242–276), `_flip_problem(ev, events)` (279–301).
- `_blockers(states, target)` (304–313) — `__main__.py:57` 도 부른다.
- `_is_verified_name(path)` (316–317), `_refs(ev)` (320–326), `_file_problems(ev, root)` (329–337).
- `_states(events, root)` (343–365) — 사건 열 → 단계별 유효 상태.
- `_ref(path, root)` (458–465) — 증거 경로 → `{"path","sha256"}`.
- `_git_sha(root)` (468–473) — `git rev-parse HEAD`, 실패하면 `"unknown"`.

## 3. 데이터 흐름

**입력**

- 원장 파일 `research/logs/<study>/PIPELINE.jsonl`(UTF-8, `\n` 구분 JSON 줄). 줄의 키: `study, stage(int), stage_name, status,
  evidence(list[{path, sha256}]), reviewer({path, sha256}|null), approval(dict|null), forward_evidence({path, sha256}|null),
  data_fingerprint, reason, backfill(YYYY-MM-DD|null), git_sha, ts(KST ISO, 초 단위), prev(앞 줄 sha|null), sha`(523–542).
- 증거 파일: 레포 상대 경로. 바이트 sha256 으로 묶는다(161–162, 465).
- 호출자 인자: `record_stage` 의 경로 문자열·사유·승인 dict(`date`, `quote`, `expires`, `max_amount_krw`, 선택 `basket_hash`).
- 시계: `_now()`(KST). 승인 날짜의 미래 여부(184), 기록 `ts`(504), 만료 확인(449)에 쓴다.
- git: `record_stage` 가 `git rev-parse HEAD` 를 `root` 에서 돌린다(470).

DB·가격·거래대금은 읽지 않는다. `data_fingerprint` 는 적기만 하고 다시 계산하지 않는다(`docs/PIPELINE.md:158`).

**처리 — 읽기 경로** (`read_events`, 368–405)

1. 경로를 만든다. `ledger_path` → `_check_study`(149). 파일이 없으면 `[]`(371–372).
2. `split("\n")` 으로 줄을 나눈다(376). `splitlines` 를 쓰지 않는 이유는 375행 주석에 있다. 인용문 속 U+2028 때문에 한 줄이 둘로
   쪼개지지 않게 하려는 것이다. 마지막 빈 조각 하나만 버린다(377). 중간의 빈 줄은 JSON 오류로 손상 처리된다.
3. 줄마다 다음을 차례로 본다. JSON 파싱(380), dict 여부(383), `sha == event_sha(ev)`(385), `prev == 앞 줄 sha`(387),
   `study` 일치(389), `_shape_problems` 또는 `_event_problems`(391), `_flip_problem` 또는 `_approval_timing_problem`(394).
   pass·skip 이면서 backfill 이 아닌 줄에는 그 시점까지 접은 상태(파일 해시는 보지 않음, `root=None`)의 `_blockers` 를
   다시 계산한다(398–402). 하나라도 어긋나면 `LedgerCorrupt` 다. 건너뛰지 않는다.
4. 순서는 파일의 줄 순서다. `ts` 의 단조성은 검사하지 않는다(`docs/PIPELINE.md:78` 에 위조는 못 막는다고 적혀 있다).

**처리 — 상태 접기** (`_states`, 343–365)

- 단계마다 **마지막 줄**을 그 단계의 사건으로 삼는다(345–347). 줄이 없으면 `pending`.
- pass, 또는 4단계 skip 이면 그 줄 뒤에 더 앞 단계의 줄이 있는지 본다. 있으면 "다시 기록됐다"를 `why` 에 넣는다(356–358).
  그 뒤 줄이 fail 이어도 마찬가지다.
- `root` 가 있으면 최신 줄의 증거·검증 문서·전진 증거 해시를 다시 잰다(359–360).
- `why` 가 있고 상태가 fail 이 아니면 `stale` 로 바꾼다(362–363). fail 은 fail 로 남는다.

**처리 — 게이트** (`require_stage` 416–432, `_blockers` 304–313)

- 대상 단계보다 앞인 단계 가운데 열려 있지 않은 것(pass·skip 아님)을 모은다. 11단계가 대상이면 9·10 의 `pending` 만 봐준다(310).
- blocker 가 있으면 `StageGateError(blockers=...)`. 대상 단계 자신의 fail·stale 은 막지 않는다(419–420 docstring).

**처리 — 기록** (`record_stage`, 476–546)

```
_parse_stage → read_events(손상이면 중단) → draft 로 _event_problems(파일 전 행 규칙)
  → pass·skip 이면 _blockers(_states(events, base))  ← 이때는 앞 단계 증거 해시까지 본다
  → _ref 로 증거·검증 문서·전진 증거 해시, 검증 문서 본문에 "리뷰|review" 가 있는지(518)
  → ev 조립(prev = 마지막 sha, backfill=None, git_sha) → _flip_problem / _approval_timing_problem
  → ev["sha"] = event_sha(ev) → open("a") 로 한 줄 덧붙임(544–545)
```

**출력**

- `read_events`: 검증된 사건 dict 목록(파일 순서).
- `study_states`·`require_stage`: `StageState` 11개(1→11 순).
- `require_execution_approval`: 승인 dict 의 얕은 사본(448).
- `record_stage`: 적은 줄 dict. **부수효과**: 원장 폴더를 만들고(543) 원장 파일에 한 줄을 append 한다(544–545). 기존 줄을 다시 쓰는
  경로는 없다. `git rev-parse` 서브프로세스(470).
- `verify`: 문제 문장 목록. 부수효과 없음.

**흐름도**

```
research/logs/<study>/PIPELINE.jsonl ──read_events──▶ [ev...] (체인·행 규칙·순서 검증, 어긋나면 LedgerCorrupt)
                                                         │
                         증거 파일 sha256 ◀──_file_problems─┤
                                                         ▼
                                                 _states → [StageState×11]
                                                         │
             러너 ──require_stage(study, k)──▶ _blockers ─┴─▶ 통과(상태 반환) / StageGateError
             주문 ──require_execution_approval──▶ 10단계 pass + 만료·금액·바구니 ─▶ 승인 dict / StageGateError
             CLI  ──record_stage──▶ 행 규칙 → 앞 단계 열림 → 해시 → flip·승인 시점 → append 한 줄
```

## 4. 의존 관계

**import**: 표준 라이브러리 `hashlib, json, re, subprocess, dataclasses, datetime, pathlib, typing` 와 내부 `swing_it.pipeline.stages.Stage`(26).
pandas·numpy 는 쓰지 않는다. `tests/test_pipeline_gate.py:921` 의 `test_gate_stays_dependency_free` 와
`tests/test_pipeline_checks.py:231` 의 `test_gate_does_not_pull_the_book_in` 이 이를 고정한다.

**이 파일을 쓰는 곳**(src·scripts·examples·tests·research grep):

- `require_stage`: 러너 11곳. `research/experiments/smallcap_s1.py:23`, `smallcap_s2.py:21`, `smallcap_s3.py:20`, `smallcap_s4.py:153`,
  `smallcap_recheck.py:74`, `thinband_s1.py:21`, `thinband_s2.py:23`, `thinband_s3.py:23`, `thinband_s8.py:23`, `thinband_s9.py:135`,
  `examples/pipeline_rank_book.py:119`. import 는 모두 `from swing_it.pipeline import Stage, require_stage` 형식이다.
- `scripts/check_guardrails.py:499`(`_load_gate`). `gate.Stage.parse` 를 770행, `gate.verify` 를 827행, `gate.LEDGER_NAME` 을 830–831행에서 쓴다.
- `src/swing_it/pipeline/__init__.py:9-20`(재수출), `src/swing_it/pipeline/__main__.py:45-46`(CLI).
- `require_execution_approval`: 호출하는 src·research 코드가 없다. 시험(`tests/test_pipeline_gate.py:402-475`)과 린트 (l) 픽스처
  (`tests/test_check_guardrails.py:106`)에만 나온다.
- 시험: `tests/test_pipeline_gate.py`(98개 시험), `tests/test_pipeline_ledgers.py:14`, `tests/test_pipeline_example_study.py:16`.

## 5. 함수별 심층 리뷰

### 상수와 정규식 (53–73)
- `_STUDY = [a-z][a-z0-9_]*\Z` 를 `match` 로 쓰므로 앞뒤가 모두 고정된다. 경로 조작(`..`, `/`)이 불가능하다.
- `_VERIFIED_DOC` 은 파일 **이름**만 본다(`foo_verified.md`, `REVIEW_x.md`). 경로의 폴더는 묻지 않는다. 다른 연구의 검증 문서도
  통과하는데, `docs/PIPELINE.md:153` 이 이를 의도라고 적었다.
- `_KST` 는 고정 +09:00 이다. 한국은 서머타임이 없어 문제없다.

### `_strict_day` (80–87)
`date.fromisoformat` 이 `20261102`·`2026-W45-1` 도 받는 것(파이썬 3.11+)을 막으려고 정규식을 먼저 건다. 문자열이 아니면 `None` 이다.
`2026-02-30` 처럼 형식은 맞는데 없는 날도 `ValueError` 를 잡아 `None` 으로 돌린다.

### 예외 계층 (90–103)
`RecordRejected`·`LedgerCorrupt` 가 `StageGateError` 의 하위 클래스다. 그래서 CLI 는 `StageGateError` 하나만 잡는다
(`__main__.py:150`). 반대로 `verify` 는 `LedgerCorrupt` 만 잡는다. 연구 이름 위반으로 `_check_study` 가 던지는 기본
`StageGateError` 는 빠져나간다(아래 `verify` 항목).

### `StageState` (106–122)
frozen dataclass 다. `open` 은 `status in ("pass","skip")` 이다. `describe()` 는 `why` 가 있으면 그것을, 없으면 사유를 붙인다.
`event` 는 그 단계 최신 줄의 dict 원본이다. dataclass 는 frozen 이어도 dict 는 바꿀 수 있다. `require_execution_approval` 은
`dict(...)` 로 사본을 만들어 돌려준다(448). 다른 경로는 원본을 그대로 넘긴다.

### `_repo_root` / `_root` (125–131)
`Path(__file__).resolve().parents[3]` 이다. `src/swing_it/pipeline/gate.py` 기준으로 레포 루트를 가리키려면 편집 설치이거나
`src` 를 경로에 넣은 경우여야 한다. 비편집 설치라면 `site-packages` 의 부모(`.../lib/python3.x`)를 가리킨다. 그 경우 원장 경로가 엉뚱한
곳에 생긴다. CLI `record` 는 `__main__._refuse_other_repo` 로 이를 거른다. 단 지금 폴더가 git 레포가 아니면 그 검사도 조용히
통과한다(`__main__.py:80-83`). `_root` 는 호출 때마다 `_repo_root()` 를 부른다. 테스트의 monkeypatch 를 위해서다(130 주석).

### `ledger_path` / `list_studies` (147–154)
`ledger_path` 는 연구 이름을 검사한 뒤 경로만 만든다. `list_studies` 는 glob 결과의 폴더 이름을 **검사 없이** 돌려준다. 대문자나 하이픈이 든
폴더에 원장이 있으면 그 이름이 `verify()` 로 넘어간다. 지금 `research/logs` 의 원장 폴더 5개(`ml_forecast`, `pead_forward`,
`pead_optimizer`, `smallcap`, `thinband`)는 모두 규칙에 맞는다.

### `event_sha` (165–168)
`sha` 키만 뺀 나머지를 `sort_keys=True, ensure_ascii=False` 로 직렬화해 해시한다. 기록(542)과 읽기(385)가 같은 함수를 쓴다.
해시 대상은 **파싱한 dict** 이고 원문 바이트가 아니다. 그래서 공백이나 키 순서만 바꾼 손편집은 잡지 못한다. 의미가 같아 해는 없다.
`prev` 도 해시에 들어가므로 체인이 성립한다. 키가 없는 해시라 위조를 막지는 못한다(`docs/PIPELINE.md:78`).

### `_approval_problem` (174–197)
승인 한 건의 모양을 본다. 인용문이 비지 않았는지, 날짜가 엄격 ISO 이고 미래가 아닌지, 만료가 [승인일, 승인일+92] 안인지,
`max_amount_krw` 가 bool 이 아닌 유한 양수인지, `basket_hash` 가 있다면 비지 않은 문자열인지를 본다.
- `not 0 < amount < inf` 는 NaN 도 거른다. 비교가 모두 False 이기 때문이다.
- `numpy.float64` 는 `float` 의 하위 클래스라 통과한다. `numpy.int64` 는 `int` 가 아니라 거부된다.
- 읽기 때도 이 함수가 돈다(`_event_problems` 경유). "미래 날짜" 검사가 그 시점의 `_now()` 를 쓴다. 이미 적힌 줄은 시간이 흐를수록
  과거가 되므로 읽기에서 새로 깨지지는 않는다.

### `_approval_timing_problem` (200–211)
10단계 pass 에만 적용한다. 승인일이 **가장 최근** 9단계 pass 의 `ts` 날짜보다 앞서면 거부한다. 기록 `ts` 날짜와 승인일의 차가 14일을
넘어도 거부한다. 9단계 pass 가 없으면 첫 검사를 건너뛴다. 하지만 9단계는 skip 할 수 없고, 10단계 pass 는 앞 단계가 열려야 적히므로
실제로 그 경우는 생기지 않는다. 날짜는 모두 KST `ts` 의 앞 10자다.

### `_backfill_problem` (214–226)
소급 줄은 10단계에서 금지된다. 날짜 ≤ 2026-11-02 여야 하고, 그 줄의 `ts` 도 ≤ 2026-11-02 여야 한다. `record_stage` 는 늘
`backfill: None` 을 적으므로(534) 새로 소급하는 길은 없다. 이 검사는 읽기 전용이다. 문자열 비교 `written[:10] > BACKFILL_CUTOFF` 는
ISO 형식이 `_shape_problems` 로 먼저 보장되므로 날짜 비교와 같다.

### `_shape_problems` (229–239)
`stage` 가 int 인지(bool 도 int 라 통과한다. `True` → 1단계), `ts` 앞 10자가 엄격 날짜인지, `evidence` 가 list 인지, 모든 참조가
`{path:str, sha256:str}` 인지를 본다. 이 검사가 앞서므로 뒤의 규칙 검사가 `KeyError` 로 죽지 않는다(`tests/test_pipeline_gate.py:694`,
`:737`, `:781`).

### `_event_problems` (242–276)
한 줄만 보고 판단하는 규칙을 모은다.
- 상태는 `STATUSES` 중 하나여야 한다. 모르는 상태면 다른 규칙은 보지 않고 바로 돌려준다(249–250).
- 모든 상태에 사유가 필요하다(254–255).
- `NOT_SKIPPABLE` 단계는 skip 할 수 없다. 4단계 skip 에는 증거가 필요하다(256–259).
- pass 에는 증거가 필요하고, `RESULT_STAGES` pass 에는 검증 문서 이름이 필요하다(260–264).
- 10단계 pass 에는 승인 모양과 전진 증거가 필요하다(265–270). 10단계가 아닌 줄에 승인·전진 증거가 있으면 거부한다(271–272).
- 마지막으로 소급 규칙을 본다(273–275).

`record_stage` 는 파일을 열기 **전에** draft 로 이 함수를 부른다(498–508). 사유 누락이 "파일 없음" 뒤에 가려지지 않게 하려는 것이다.

### `_flip_problem` (279–301)
fail 을 푸는 조건이다. 같은 단계 줄을 뒤에서부터 보며 **연속한 fail** 을 모은다(286–289). 마지막 pass·skip 을 만나면 멈춘다.
- fail 이 없으면 통과다.
- 새 줄이 skip 이면 거부한다.
- 새 줄이 pass 이면, 새 증거 sha 집합이 fail 들이 묶은 모든 참조(증거·검증 문서·전진 증거) sha 집합의 **부분집합**일 때 거부한다(295–297).
  새 검증 문서 sha 가 fail 들의 검증 문서 sha 중 하나와 같아도 거부한다(298–300).

발견:
- **(Medium)** 296행의 `if old and ...` 때문에, fail 줄에 증거와 검증 문서가 모두 없으면 증거 비교를 통째로 건너뛴다. 검증 문서 비교도
  fail 쪽 검증 문서가 없으면 빈 집합과 비교하게 된다. fail 은 증거 없이 사유만으로 적을 수 있다(`_event_problems` 는 pass 에만 증거를
  요구한다). 그래서 **pass(E1, R1) → fail(사유만) → pass(E1, R1)** 순서가 그대로 받아들여진다. "늦게 드러난 실패"를 적는 전형적인
  경로(`record_stage` docstring 491–492)가 이것이다. 그런데 fail 직전의 pass 와 똑같은 증거·검증 문서로 게이트를 다시 열 수 있다.
  `docs/PIPELINE.md:71` 의 "같은 증거·같은 검증 문서로 뒤집을 수 없다"는 fail 줄이 증거를 가졌을 때만 성립한다. 시험
  `test_a_fail_cannot_be_flipped_on_the_same_evidence`(`tests/test_pipeline_gate.py:157`)와
  `test_flip_rule_looks_past_a_second_fail`(`:172`)은 fail 에 증거가 있는 경우만 다룬다. 제안은 둘 중 하나다. 비교 대상 `old` 에 fail
  묶음 직전의 pass 줄 참조를 포함하거나, fail 에도 증거를 요구한다.
- (Info) "새 증거"는 sha 가 하나라도 다르면 된다. 옛 증거에 아무 파일이나 하나를 더하면(상위집합) 통과한다. 증거의 질은 강제하지
  않는다는 문서(`docs/PIPELINE.md:153`)와 일관된다.

### `_blockers` (304–313)
대상보다 앞이면서 열리지 않은 단계를 모은다. 11단계만 9·10 의 `pending` 을 봐주고, fail·stale 은 그대로 막는다. 상태 목록은 늘
1→11 순이다. 그래서 `__main__._print_status` 의 `shut[0]` 은 가장 앞의 blocker 다.

### `_refs` / `_file_problems` / `_is_verified_name` (316–337)
`_refs` 는 증거 목록에 검증 문서와 전진 증거를 더한다. 값이 `None` 이 아니면 빈 dict 도 싣는다. 모양 검사가 잡게 하려는 것이다(324).
`_file_problems` 는 `root / path` 가 파일인지, 해시가 같은지를 본다. CI 체크아웃에 없는 파일(무시 목록 등)을 증거로 적으면 CI 의
`verify` 가 "증거 파일이 없다"로 빨개진다. 증거가 커밋되도록 강제하는 효과다.

### `_states` (343–365)
읽기 흐름은 §3 에 적었다. 덧붙일 점:
- 되돌아가기 판정은 "그 뒤 줄 가운데 더 앞 단계의 줄"이다. 앞 단계 fail 도 뒤의 pass 를 stale 로 만든다
  (`test_a_fail_on_an_earlier_stage_also_invalidates_later_passes`, `tests/test_pipeline_gate.py:523`).
- 4단계가 아닌 skip 은 되돌아가기로 stale 이 되지 않는다. 문서(`docs/PIPELINE.md:147`)와 같다.
- 11단계 pass 를 9단계 pending 동안 적어 두었다가 나중에 9단계 판정(pass 또는 fail)을 적으면, 11단계는 "9단계가 더 나중에 다시
  기록됐다"로 stale 이 된다. 전진 북은 판정 뒤 11단계를 다시 적어야 한다. (Info — 규칙대로 동작하지만 `docs/PIPELINE.md:89-92` 에는
  적혀 있지 않다.)

### `read_events` (368–405)
흐름은 §3 에 적었다. 경계값:
- 빈 파일이면 `[""]` 에서 마지막 빈 조각을 버려 `[]` 이 된다.
- 마지막 줄에 `\n` 이 없어도 정상으로 읽는다(377). `record_stage` 의 append 와 만나면 문제가 된다(아래).
- CRLF 면 `\r` 이 남지만 `json.loads` 가 뒤 공백으로 받아들인다.
- BOM 은 JSON 오류로 손상 처리된다.
- 순서 검사(398–402)는 파일 해시를 보지 않는다(`_states(events, None)`). 증거가 나중에 바뀌었다는 이유로 옛 줄이 손상 처리되지 않게
  하려는 것이다. 맞는 선택이다.
- 비용: 줄마다 `_states` 를 다시 접는다(399). O(n²) 지만 원장은 수십 줄이다.

### `study_states` / `require_stage` (408–432)
`study_states` 는 읽기와 접기(파일 해시 포함)를 묶는다. `require_stage` 는 blocker 가 있으면 사람이 읽을 메시지와 `status` 명령을
안내한다. 대상 단계 자신의 상태는 보지 않는다. 그래서 fail 을 다시 돌릴 수 있다(`tests/test_pipeline_gate.py:130`). 게이트는
호출 시점에 한 번 확인한다. 러너가 도는 동안 증거가 바뀌는 것은 보지 않는다(Info, TOCTOU — 실수 방지 장치로서는 충분하다).

### `require_execution_approval` (435–455)
`require_stage(…, 10)` 으로 1~9 를 확인한 뒤 10단계 상태가 정확히 `pass` 인지 본다. stale·skip·pending 이면 거부다. 그다음 만료,
금액, 바구니를 확인한다.
- 만료일 당일은 허용한다(`>` 비교, 449).
- `not amount_krw <= max` 라서 NaN 금액은 거부된다. 음수와 0 은 통과한다(Info — 주문 경로가 금액을 잘못 넘겨도 게이트는 잡지 않는다).
- 같은 승인을 여러 번 쓰는 것은 막지 않는다. 주문 원장이 없다(`docs/PIPELINE.md:76`).
- 이 함수를 부르는 실주문 코드는 main 에 없다. 린트 (l) 이 주문 모듈 import 를 감시한다(`scripts/check_guardrails.py:869-870`).

### `_ref` (458–465)
절대경로와 `..` 를 거부하고, 파일인지 확인한 뒤 sha 를 잰다. `PurePosixPath` 라서 윈도우식 역슬래시는 파일명 문자로 취급된다(이
레포는 리눅스 전용이라 무관하다). 심볼릭 링크는 따라간다. 레포 밖을 가리키는 링크도 통과한다(Info). 이 원장 자신
(`PIPELINE.jsonl`)을 증거로 적으면 다음 줄을 쓰는 순간 해시가 바뀌어 곧바로 stale 이 된다. 스스로 막히는 것이라 위험하지는 않다.

### `_git_sha` (468–473)
`HEAD` 만 적고 작업 트리가 더러운지는 적지 않는다(Info). git 이 없거나 실패하면 `"unknown"` 이다.

### `record_stage` (476–546)
흐름은 §3 에 적었다.
- `evidence` 에 문자열 하나를 넘기면 `list("path")` 가 글자 단위로 쪼개진다. 각 글자를 경로로 보아 "증거 파일이 없다"로 거부되므로
  안전 쪽으로 실패한다(Info).
- 검증 문서 본문을 `read_text(encoding="utf-8")` 로 읽는다(518). 바이너리나 다른 인코딩의 파일이면 `UnicodeDecodeError` 가 그대로
  올라와 CLI 의 `StageGateError` 처리 밖으로 나간다(Info).
- 기록 앞의 열림 확인(510–514)은 앞 단계 증거 해시까지 본다. 앞 단계 증거를 고쳤다면 그 단계를 다시 적기 전에는 뒤를 적을 수 없다.
- **(Low) 동시 기록.** 읽기(496)와 append(544) 사이에 잠금이 없다. 두 프로세스가 같은 원장에 동시에 기록하면 둘 다 같은 `prev` 를 단다.
  그러면 두 번째 줄에서 체인이 끊겨 원장 전체가 `LedgerCorrupt` 가 되고 모든 단계가 막힌다. 지금 기록 경로는 사람이 치는 CLI 뿐이라
  확률은 낮다. 막힌 뒤 복구하려면 손으로 원장을 고쳐야 하는데, 그건 CI 의 앞부분 대조 규칙과 충돌한다. `fcntl.flock` 같은 파일 잠금
  하나로 막을 수 있다.
- **(Low) 끝 개행.** append 는 앞 내용이 `\n` 으로 끝난다고 가정한다(545). 편집기나 머지 도구가 마지막 개행을 지운 원장도 읽기는
  통과한다(377). 그 상태에서 새 줄을 쓰면 두 JSON 이 한 줄에 붙어 원장이 손상된다. `docs/PIPELINE.md:149` 는 머지 충돌 때 사람이
  원장을 다루라고 안내하므로 생길 수 있는 경로다. append 전에 마지막 바이트를 확인하거나, 읽기에서 끝 개행이 없으면 손상으로 처리하는
  방법이 있다.

### `verify` (549–565)
연구별로 `read_events` 를 하고, `LedgerCorrupt` 는 문장으로 바꾼다. 최신 줄들의 증거 해시를 다시 본다. 되돌아가기로 생긴 stale 은
문제로 치지 않는다. `_file_problems` 만 모으기 때문이다.
- **(Low)** `list_studies` 가 이름 규칙을 어기는 폴더를 돌려주면 `read_events` → `ledger_path` → `_check_study` 가 `LedgerCorrupt` 가 아닌
  `StageGateError` 를 던진다. 그러면 558–561행이 잡지 못해 **모든 연구의 검사가 중단된다**. CI(`scripts/check_guardrails.py:827`)에서는
  메시지 하나 없이 예외로 끝난다. 지금 폴더 이름은 모두 규칙에 맞으므로 잠재 결함이다. 559행에서 `StageGateError` 를 잡거나
  `list_studies` 에서 거르면 된다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/pipeline/gate.py:295-300` | 증거 없는 fail(사유만) 뒤에는 fail 직전 pass 와 **똑같은** 증거·검증 문서로 다시 pass 를 적을 수 있다. `old` 가 비면 비교를 건너뛴다. "같은 증거로 뒤집기 금지"가 늦은 fail 경로에서 무력하다 | 비교 집합에 fail 묶음 직전 pass 의 참조를 넣거나, fail 에도 증거를 요구한다. 시험을 추가한다 |
| 2 | Low | `src/swing_it/pipeline/gate.py:496,537,544-545` | 기록에 잠금이 없다. 동시 기록이면 같은 `prev` 를 가진 줄이 둘 생겨 원장 전체가 `LedgerCorrupt` 가 된다 | append 구간에 파일 잠금 |
| 3 | Low | `src/swing_it/pipeline/gate.py:377,544-545` | 끝 개행이 없는 원장도 읽기는 통과하지만, 다음 append 가 앞 줄에 붙어 손상된다 | append 전에 끝 바이트를 확인하거나, 읽을 때 끝 개행 누락을 손상으로 처리 |
| 4 | Low | `src/swing_it/pipeline/gate.py:152-154,556-561` | `verify()` 가 `LedgerCorrupt` 만 잡는다. 이름 규칙을 어긴 원장 폴더가 하나라도 있으면 전체 검사가 예외로 중단된다(CI 포함) | `StageGateError` 를 잡거나 `list_studies` 에서 거른다 |
| 5 | Info | `src/swing_it/pipeline/gate.py:356-358` | 9단계 pending 중에 적은 11단계 pass 는 9단계 판정을 적는 순간 stale 이 된다. 문서에 없는 운영 절차다 | `docs/PIPELINE.md` 의 "전진 중인 페이퍼 북"에 한 줄 추가 |
| 6 | Info | `src/swing_it/pipeline/gate.py:451` | 승인 금액 검사는 상한만 본다. 0·음수 `amount_krw` 도 통과한다 | 필요하면 `amount_krw > 0` 도 확인 |
| 7 | Info | `src/swing_it/pipeline/gate.py:518` | 검증 문서가 UTF-8 이 아니면 `UnicodeDecodeError` 가 `RecordRejected` 가 아닌 채로 올라온다 | 감싸서 `RecordRejected` 로 |
| 8 | Info | `src/swing_it/pipeline/gate.py:125-126` | 비편집 설치에서는 레포 루트 추정이 `site-packages` 의 부모가 된다. CLI `record` 의 다른 레포 거부가 git 밖에서는 꺼진다(`__main__.py:80-83`) | 루트를 못 찾으면 거부 |

## 7. 테스트 커버리지

- `tests/test_pipeline_gate.py`(998줄, 시험 98개)가 직접 시험한다. 덮는 것:
  - 순서와 blocker: 82–128행.
  - fail·skip·flip: 121–182행. 증거가 있는 fail 만 다룬다.
  - 사유·skip 금지·4단계 skip 증거: 182–231행.
  - 11단계 모니터링 예외: 250–281행.
  - 증거·검증 문서 규칙: 291–365행.
  - 10단계 승인 모양·시점·만료·금액·바구니·전진 증거: 378–475행. U+2028 은 425행.
  - 되돌아가기와 stale: 477–584행.
  - 체인·손상·위조(꼬리 삭제 제외): 597–765행.
  - 소급: 795–830행.
  - CLI: 838–921행.
  - 의존성 없음: 921행.
  - 러너 통합: 970–993행.
- `tests/test_pipeline_ledgers.py` — 실제 원장 5개의 `verify`, 소급 줄 고정, 실제 상태(50–117행).
- `tests/test_pipeline_example_study.py` — 예제 러너가 게이트 앞에서 멈추는지(51–73행).
- `scripts/check_pipeline_mutations.py` + `tests/pipeline_mutations.toml` — 변이를 넣어 시험이 빨개지는지 본다(`docs/PIPELINE.md:100`).

덮지 않는 경로:
- 증거 없는 fail 뒤 이전 pass 증거로 다시 pass(발견 1).
- 동시 기록(발견 2), 끝 개행 없는 원장에 append(발견 3).
- `verify()` 의 이름 위반 폴더(발견 4).
- 11단계 pass 가 9단계 판정으로 stale 이 되는 경우(발견 5).
- `require_execution_approval` 의 0·음수 금액.
