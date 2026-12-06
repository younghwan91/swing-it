# `src/swing_it/diagnostics/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 62줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.diagnostics` 패키지의 공개 표면이다. 백테스트 사후 진단 세 가지와 다중검정 원장을 묶는다(docstring 1–12행).
- R-멀티플 분포
- 취약성
- 배포 준비도 신호

라이브러리 경계는 leaf 패키지다. numpy 와 krx-quant-core(fragility·trials·Sharpe 보정의 정본)만 import 하고 `research/` 를 import 하지
않는다. 렌즈는 개별 트레이드 R-멀티플 분포뿐이다. 평균 헤드라인, 복리 자본곡선, 포트폴리오 프레이밍은 담지 않는다.

## 2. 공개 API

`__all__`(40–62행) 15개:

| 이름 | 출처 | 정의 줄(이 파일) |
|---|---|---|
| `record_trial`, `count_trials`, `read_trials`, `ledger_path`, `config_fingerprint` | `.trials` | 25–31 |
| `r_multiples`, `dist_shape`, `selection_curve`, `conviction_analysis`, `hold_curve` | `.r_distribution` | 32–38 |
| `monster_share`, `max_loss_streak`, `tail_removal`, `median_trade`, `win_conditional`, `fragility_report` | `.fragility` | 16–23 |
| `gate_report` | `.gate_report` | 24 |

`hac`(`ols_hac`, `nw_t_rows`)와 `runs`(`record_gate_run`)는 재수출하지 않는다. 쓰는 쪽은 `swing_it.diagnostics.hac` 처럼 하위 모듈 경로로
import 한다.

## 3. 데이터 흐름

재수출만 한다. import 할 때의 부수효과는 하위 모듈 로드뿐이고, krx-quant-core `stats.fragility`·`stats.sharpe`·`stats.trials` 가 함께
로드된다. 파일·네트워크 접근은 없다.

```
swing_it.diagnostics ─▶ .fragility(core) ─▶ .gate_report(core sharpe) ─▶ .trials(core trials) ─▶ .r_distribution(numpy)
(하위 모듈 hac·runs 를 직접 import 해도 이 __init__ 이 먼저 실행된다)
```

## 4. 의존 관계

- import: `.fragility`, `.gate_report`, `.trials`, `.r_distribution`(16–38).
- 패키지 경로(`from swing_it.diagnostics import …`)로 쓰는 곳(grep): `tests/test_diagnostics_rdist.py:13`,
  `tests/test_prop_gate.py:166,191,210,241`(`import trials`). 나머지 호출자는 하위 모듈을 직접 import 한다(각 모듈 리뷰 §4).

## 5. 함수별 심층 리뷰

함수가 없다. 확인한 점:
- **(Info)** docstring 10–11행은 trials 를 "유일하게 파일시스템을 만지는 모듈"이라고 한다. 하지만 같은 패키지의 `runs.py` 도 core
  `start_run` 을 거쳐 `research/runs/<label>/RUNS.jsonl` 과 `TRIALS.jsonl` 에 쓴다. docstring 의 모듈 목록(7–11행)에 `hac`·`runs` 가
  없다. 패키지가 커진 뒤 갱신되지 않은 것이다.
- **(Info)** `hac.py` docstring 은 "numpy 만 쓴다"고 하지만, `swing_it.diagnostics.hac` 를 import 하면 이 `__init__` 이 먼저 돌아 core 를
  불러온다. core 는 `pyproject.toml:21` 의 필수 의존(`krx-quant-core==0.7.0`)이라 실해는 없다. "numpy 만으로 돈다"는 기대는 맞지 않는다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/diagnostics/__init__.py:7-11` | 모듈 목록에 `hac`·`runs` 가 없다. "trials 만 파일시스템을 만진다"도 `runs` 와 맞지 않는다 | docstring 갱신 |

## 7. 테스트 커버리지

`tests/test_diagnostics_rdist.py:13` 이 패키지 경로로 13개 이름을 import 해 간접으로 덮는다. 재수출 목록 자체를 고정하는 시험은 없다.
