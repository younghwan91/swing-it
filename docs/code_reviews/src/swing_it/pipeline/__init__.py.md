# `src/swing_it/pipeline/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 35줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.pipeline` 패키지의 공개 표면이다. docstring(1–5행)에 따르면 여기서는 **게이트만** 내보내고 표준 라이브러리만 쓴다. 단계의
실제 구현은 `swing_it.features`·`swing_it.book`·`swing_it.validation` 에 있고, 표는 `stages.STAGE_FUNCTIONS` 다. 경계 검사
`swing_it.pipeline.checks` 는 numpy·pandas 가 필요하다. 그래서 재수출하지 않고 따로 import 하게 둔다. 그 결과 `scripts/check_guardrails.py`
처럼 의존성이 없는 환경에서도 `from swing_it.pipeline import gate` 가 돈다.

## 2. 공개 API

| 이름 | 종류 | 출처 | 정의 줄 |
|---|---|---|---|
| `gate` | 모듈 | `swing_it.pipeline.gate` | 9 |
| `LedgerCorrupt` | 예외 클래스 | `gate.py:102` | 11 |
| `RecordRejected` | 예외 클래스 | `gate.py:98` | 12 |
| `StageGateError` | 예외 클래스 | `gate.py:90` | 13 |
| `StageState` | dataclass | `gate.py:106` | 14 |
| `record_stage` | 함수 | `gate.py:476` | 15 |
| `require_execution_approval` | 함수 | `gate.py:435` | 16 |
| `require_stage` | 함수 | `gate.py:416` | 17 |
| `study_states` | 함수 | `gate.py:408` | 18 |
| `verify` | 함수 | `gate.py:549` | 19 |
| `Stage` | IntEnum | `stages.py:22` | 21 |

`__all__`(23–35행)은 위 11개와 같다. 시그니처는 `gate.py.md` 와 `stages.py.md` 에 있다.

## 3. 데이터 흐름

재수출만 한다. import 할 때의 부수효과는 `gate`·`stages` 모듈 로드뿐이다(파일·네트워크 없음).

```
swing_it.pipeline ──import──▶ gate(표준 라이브러리) ──▶ stages(enum)
                   (checks 는 import 하지 않음 → numpy·pandas 불필요)
```

## 4. 의존 관계

- import: `swing_it.pipeline.gate`(9–20), `swing_it.pipeline.stages.Stage`(21).
- 쓰는 곳(grep, `from swing_it.pipeline import …`):
  - 러너 10곳: `research/experiments/smallcap_s1.py:11`, `smallcap_s2.py:10`, `smallcap_s3.py:9`, `smallcap_s4.py:16`,
    `smallcap_recheck.py:12`, `thinband_s1.py:10`, `thinband_s2.py:11`, `thinband_s3.py:11`, `thinband_s8.py:11`, `thinband_s9.py:14`.
  - 예제: `examples/pipeline_rank_book.py:28`.
  - `scripts/check_guardrails.py:499`(`from swing_it.pipeline import gate`).
  - 시험: `tests/test_pipeline_gate.py:16`, `tests/test_pipeline_ledgers.py:14`, `tests/test_pipeline_example_study.py:16`,
    그리고 `tests/test_check_guardrails.py` 의 픽스처 문자열.

## 5. 함수별 심층 리뷰

함수가 없다. 확인한 점:
- `checks` 를 재수출하지 않는 것이 의도대로 지켜진다. `tests/test_pipeline_checks.py:231`(`test_gate_does_not_pull_the_book_in`)과
  `tests/test_pipeline_gate.py:921`(`test_gate_stays_dependency_free`)이 패키지 import 가 무거운 모듈을 끌어오지 않는지 본다.
- `gate` 의 `__all__` 에 있는 `ledger_path`·`read_events`·`event_sha` 등은 여기서 재수출하지 않는다. 쓰려면 `pipeline.gate.<이름>` 으로
  접근한다. CLI 와 린트가 그렇게 한다.

## 6. 발견 사항 요약

발견 없음.

## 7. 테스트 커버리지

간접으로 덮인다. 위 시험 파일들이 패키지 경로로 import 하고, `tests/test_pipeline_gate.py:914`(`python -m swing_it.pipeline status`)가
패키지와 `__main__` 연결을 본다.
