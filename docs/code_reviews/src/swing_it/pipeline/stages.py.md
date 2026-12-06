# `src/swing_it/pipeline/stages.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 82줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파이프라인 11단계의 **이름과 순서**를 정의한다. docstring(1행)은 "순서가 곧 규칙이다"라고 말한다. `IntEnum` 의 값 순서가 게이트의
"앞 단계" 판정(`gate._blockers` 의 `st.stage >= target`)에 그대로 쓰인다. 표준 라이브러리만 쓰는 이유도 docstring 에 있다.
`scripts/check_guardrails.py` 가 패키지 설치 없이 읽어야 하기 때문이다.

`STAGE_FUNCTIONS` 는 단계마다 실제 구현 함수를 가리키는 표다. `docs/PIPELINE.md:9-21` 표와 같아야 하고, 시험이 경로·심볼의 실재와
문서 일치를 본다(59행 주석).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `Stage` | `IntEnum` | `UNIVERSE=1, DATA=2, ALPHA=3, ALPHA_VALIDATION=4, FORECAST=5, RISK_MODEL=6, PORTFOLIO=7, COSTS=8, BACKTEST=9, EXECUTION=10, ATTRIBUTION=11` | — | 22–56 |
| `Stage.ko` | 프로퍼티 | `→ str` 한글 단계 이름 | `KeyError`(일어날 수 없음) | 35–37 |
| `Stage.label` | 프로퍼티 | `→ str` `"<n>단계 <ko>"` | — | 39–41 |
| `Stage.parse` | classmethod | `(value: Stage\|int\|str) → Stage` | `ValueError`(모르는 값) | 43–56 |
| `STAGE_FUNCTIONS` | 상수 `dict[Stage, tuple[str, ...]]` | 단계 → `"경로::심볼"` 또는 `"경로"` 튜플 | — | 60–82 |

비공개: `_KOREAN` (7–19) — 번호 → 한글 이름 dict.

## 3. 데이터 흐름

- 입력: 없다. 정적 정의다. `Stage.parse` 만 호출자 값(정수, 숫자 문자열, 영문 멤버 이름)을 받는다.
- 처리 — `Stage.parse`(43–56):
  1. 이미 `Stage` 면 그대로 돌려준다.
  2. 공백을 뺀 문자열이 숫자가 아니면 `cls[value.strip().upper()]` 로 이름을 찾는다(`"alpha_validation"` → `ALPHA_VALIDATION`).
  3. 그 밖에는 `cls(int(value))` 다.
  4. `KeyError`·`TypeError`·`ValueError` 는 `ValueError("모르는 단계")` 로 바꾼다.
- 출력: `Stage` 멤버. `STAGE_FUNCTIONS` 는 문자열 튜플이다. import 하지 않으므로 이 모듈은 가볍게 남는다.

```
"4" / 4 / "alpha_validation" / Stage.ALPHA_VALIDATION ──Stage.parse──▶ Stage.ALPHA_VALIDATION ──.label──▶ "4단계 알파 검증(IC/ICIR)"
STAGE_FUNCTIONS[Stage.X] ──(시험이 파일·심볼 실재 확인)──▶ docs/PIPELINE.md 표와 대조
```

## 4. 의존 관계

- import: `enum.IntEnum` 만 쓴다.
- 쓰는 곳(grep):
  - `src/swing_it/pipeline/gate.py:26` — 모든 규칙과 상수가 `Stage` 로 정의된다.
  - `src/swing_it/pipeline/__init__.py:21`, `src/swing_it/pipeline/__main__.py:12,67`(`Stage(ev['stage']).label`).
  - `scripts/check_guardrails.py:770` — `gate.Stage.parse` 로 러너의 `PIPELINE = (study, Stage.X)` 리터럴을 해석한다.
  - `tests/test_pipeline_checks.py:25,157,175-176,190` — 단계 순서 고정, 함수 표 실재, 문서 표 일치.
  - `Stage` 는 러너 11곳이 `from swing_it.pipeline import Stage` 로 쓴다(`gate.py.md` §4 목록과 같다).

## 5. 함수별 심층 리뷰

### `Stage` (22–33)
값 1~11 이 연속이고 빈 번호가 없다. 게이트는 `for stage in Stage` 순회 순서와 정수 비교에 의존한다(`gate.py:349`, `:308`). 단계를 끼워
넣으면 기존 원장의 `stage` 정수와 뜻이 어긋난다. `tests/test_pipeline_checks.py:156` 의
`test_the_eleven_stages_are_the_users_process_in_order` 가 한글 이름 목록을 고정해 이를 막는다.

### `Stage.ko` / `Stage.label` (35–41)
`_KOREAN[int(self)]` 다. 11개 키가 모두 있어 `KeyError` 는 일어나지 않는다. 원장 줄의 `stage_name` 에 `ko` 가 들어간다
(`gate.py:526`). 이름을 바꾸면 새 줄과 옛 줄의 `stage_name` 이 달라진다. 체인 해시는 줄마다 따로 계산하므로 옛 줄이 깨지지는 않는다.

### `Stage.parse` (43–56)
- `" 4 "` 처럼 공백이 섞인 숫자는 `strip().isdigit()` 가 참이 되어 `int(" 4 ")` = 4 로 통과한다.
- `"-1"` 은 `isdigit()` 가 거짓이라 이름으로 찾다가 `KeyError` → `ValueError` 가 된다.
- **(Info)** 정수가 아닌 숫자도 받는다. `Stage.parse(4.7)` 은 `int(4.7)` = 4 로 `ALPHA_VALIDATION` 이 된다. `True` 는 1단계다. CLI 는
  문자열만 넘기고, `gate._shape_problems` 는 원장 줄의 `stage` 가 int 인지 본다. 그래서 실해는 Python API 의 오타 정도다.
- `isdigit()` 는 `"４"`(전각 숫자)와 `"²"` 같은 유니코드 숫자도 참으로 본다. `int("４")` 는 4 가 되고, `int("²")` 는 `ValueError` 로
  거부된다. 실해는 없다.

### `STAGE_FUNCTIONS` (59–82)
- 5단계는 `research/experiments/ml_forecast_models.py`(src 밖), 10단계는 `docs/execution/DESIGN.md`(문서), 11단계는 research 러너의
  `attribution_report` 를 가리킨다. `docs/PIPELINE.md:15,20,21` 의 예외 설명과 일치한다.
- 9단계에 `src/swing_it/diagnostics/hac.py::ols_hac` 가 들어 있다(79). `diagnostics` 패키지가 파이프라인 9단계의 일부라는 근거다.
- 경로·심볼 실재는 `tests/test_pipeline_checks.py:174`(`test_stage_table_points_at_real_functions`)가 보고, 썩은 포인터를 넣었을 때
  실패하는지는 `:181` 이 본다. 문서 표 일치는 `:187` 이 본다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/pipeline/stages.py:53-54` | `Stage.parse` 가 float·bool 을 `int()` 로 잘라 받는다(`4.7` → 4단계) | `isinstance(value, bool) or not isinstance(value, (int, str))` 면 거부 |

그 밖의 발견은 없다.

## 7. 테스트 커버리지

- `tests/test_pipeline_checks.py:156`(순서·이름), `:174`·`:181`(함수 표 실재·썩은 포인터), `:187`(문서 표 일치).
- `tests/test_pipeline_gate.py:107`(`test_require_accepts_int_stage`), `:114`(`test_unknown_stage_is_rejected`), `:765`(이름 위반을 두
  문 모두에서 거부).
- 덮지 않는 경로: float·bool 입력, 공백이 섞인 숫자 문자열.
