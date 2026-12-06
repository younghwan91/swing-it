# `src/swing_it/diagnostics/trials.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 58줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

**다중검정 원장**이다. 한 알파(label)에 실제로 시도한 서로 다른 config 수를 파일 `research/logs/<label>/TRIALS.jsonl` 에서 센다.
그 수가 Deflated Sharpe·t-haircut 의 N 이 된다(docstring 1–11행). docstring 은 이렇게 설명한다. N 을 사람이 손으로 적으면 규율이
아니라 부탁이 된다(GUARDRAILS §4 공백 5). 그래서 게이트(`prop_gate(config=...)` 등)가 config 를 원장에 적고, N 은 원장에서 읽는다.

구현(지문, 중복 제거, 손상 줄 무시, append-only JSONL)은 krx-quant-core `stats.trials` 로 옮겨 갔다. 코어는 설치된 패키지라 원장
위치를 추정할 수 없어 `logs_dir` 을 필수로 받는다. 이 모듈은 swing-it 의 기본 위치 `research/logs` 만 채우는 얇은 래퍼다(3–6행).

원장 규칙: 레포 CLAUDE.md 는 "원장(`TRIALS.jsonl`·`RUNS.jsonl`·…)은 코드만 덧붙인다. 손으로 고치지 않는다"고 정한다.
`.claude/settings.json:4` 가 `Edit(**/TRIALS.jsonl)` 을 막는다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `LEDGER_NAME` | 재수출 상수 | `"TRIALS.jsonl"` | — | 19 |
| `config_fingerprint` | 재수출 함수 | `(config: dict) → str` — `json.dumps(sort_keys, default=str, ensure_ascii=False)` 의 sha1 앞 16자 | — | 19 |
| `ledger_path` | 함수 | `(label: str, *, logs_dir: Path\|str\|None=None) → Path` | — | 40–42 |
| `record_trial` | 함수 | `(label: str, config: dict, *, note: str\|None=None, logs_dir=None) → str`(지문) | `OSError`, 직렬화 불가면 `TypeError` 없음(`default=str`) | 45–48 |
| `count_trials` | 함수 | `(label: str, *, logs_dir=None) → int` | `OSError`, `UnicodeDecodeError` | 51–53 |
| `read_trials` | 함수 | `(label: str, *, logs_dir=None) → list[dict]` | `OSError`, `UnicodeDecodeError` | 56–58 |

비공개 헬퍼:
- `_repo_root()` (31–32) — `Path(__file__).resolve().parents[3]`. 시험이 monkeypatch 하는 지점이다(`tests/test_prop_gate.py:169` 등).
  `runs.py:42` 도 같은 함수를 부른다.
- `_logs_dir(logs_dir)` (35–37) — 인자가 있으면 그것, 없으면 `_repo_root()/research/logs`. 호출 때마다 다시 계산한다.

## 3. 데이터 흐름

- 입력: `label`(폴더 이름), `config`(dict, 사전등록 설정), `note`(선택 문자열), `logs_dir`(선택).
- 처리(core `krx_quant_core/stats/trials.py`):
  - `record_trial` — 지문 계산 → 원장의 기존 지문 집합(`_fingerprints`, 손상 줄은 `continue`) → 이미 있으면 그 지문만 돌려준다.
    없으면 폴더를 만들고 `open("a")` 로 `{"fingerprint", "config", ["note"]}` 한 줄을 덧붙인다(core 50–63행).
  - `count_trials` — `len(_fingerprints(path))`. 파일이 없으면 0.
  - `read_trials` — 줄마다 `json.loads`. 손상 줄은 건너뛴다.
- 출력: 지문 문자열, 정수, dict 목록. **부수효과:** `record_trial` 만 원장 폴더를 만들고 한 줄을 append 한다.

**append-only 검증.** core 의 쓰기 경로는 `record_trial` 의 `path.open("a", …)` 하나다. 기존 줄을 지우거나 다시 쓰는 코드는 없다
(core `trials.py` 전체 99줄을 읽어 확인했다). 같은 지문은 다시 적지 않으므로 줄은 "서로 다른 config 의 첫 등장" 순서다
(`tests/test_trials_ledger.py:61`).

```
config ─config_fingerprint(sha1[:16])─▶ fp ─┬─(원장에 있으면)─▶ fp 반환
                                            └─(없으면)─▶ research/logs/<label>/TRIALS.jsonl  += {"fingerprint","config","note"}
research/logs/<label>/TRIALS.jsonl ─줄 파싱(손상 줄 무시)─▶ {fp} ─len─▶ N ─▶ gate_report(n_trials=N) → DSR·t-haircut
```

## 4. 의존 관계

- import: `pathlib`, `typing`, core `krx_quant_core.stats.trials`(18–19).
- 쓰는 곳(grep):
  - `src/swing_it/diagnostics/__init__.py:25-31`, `src/swing_it/diagnostics/runs.py:22,42,47`.
  - `research/experiments/prop_gate.py:39,176,178`.
  - `research/experiments/pead_optimizer_b.py:392,400`, `ml_forecast_book.py:426,495`, `ml_forecast_ic.py:174,206`.
  - `research/experiments/smallcap_s4.py:15,180,183,229,246`, `thinband_s9.py:23,156-164,184`.
  - `research/experiments/pead_optimizer_b_report.py:58-59,74-78`(`count_trials` 로 여러 원장의 N 을 합산).
  - 시험: `tests/test_trials_ledger.py:12`, `tests/test_prop_gate.py:166,191,210,241`.
  - 이 모듈을 거치지 않고 core `record_trial` 을 직접 import 하는 러너(별도 `logs_dir`): `catalyst_flow_swing_gate.py:30,165`, `news_persistence_swing.py:37,252,271`
    (`logs_dir=OUT_DIR`).
  - 이 모듈을 import 하는 파일은 총 11개다(src 2, research 7, tests 2). `pipeline/gate.py:130` 은 주석에서 언급할 뿐이다.
- 원장 파일이 있는 폴더: `research/logs/{catalyst_flow_swing, inst_flow_accel, ml_forecast, pead_concentrated, pead_optimizer, pullback_prop, smallcap, thinband}/TRIALS.jsonl`.

## 5. 함수별 심층 리뷰

### `_repo_root` / `_logs_dir` (31–37)
`gate._repo_root` 와 같은 `parents[3]` 추정이다. 편집 설치가 아니면 site-packages 의 부모를 가리킨다. core 가 `logs_dir` 를 필수로 바꾼
이유(core docstring 3–6행)가 바로 이것이다. 이 래퍼는 그 추정을 swing-it 안에서 되살린다. 편집 설치(uv 기본)에서는 맞다.

- **(Medium, 확인 필요) `kqc run` 에서 원장이 일회용 워크트리에 쌓인다.** core `kqc run` 은 simnode 에서
  `~/.kqc/wt/<repo>-<sha12>` 일회용 워크트리를 만든다. 거기서 `uv sync` 뒤 명령을 돌리고, 실행 기록만 `KQC_RUNS_ROOT=~/git/<repo>` 로
  원래 체크아웃에 남긴다(core `runtime/cli.py:14-17`, `:78-105`). `uv sync` 는 프로젝트를 편집 모드로 설치한다. 그래서 그 워크트리에서
  `_repo_root()` 는 **워크트리 경로**가 된다. 이 모듈은 `KQC_RUNS_ROOT` 를 보지 않는다. 결과적으로 `record_trial`(`prop_gate.py:176`)과
  `runs.record_gate_run` 의 `trials_dir`(`runs.py:47`)이 모두 `~/.kqc/wt/swing-it-<sha>/research/logs/<label>/TRIALS.jsonl` 에 쓴다.
  워크트리는 sha 마다 따로이므로 **N 이 커밋별로 쪼개진다.** 원래 체크아웃의 원장에도 반영되지 않는다. 그러면 DSR 이 덜 깎여
  선택편향이 과소 보정된다. 이 레포를 `kqc run` 으로 돌리는지는 확인하지 못했다. 제안: `_logs_dir(None)` 이
  `KQC_RUNS_ROOT` 가 있으면 그 아래 `research/logs` 를 쓰게 한다.

### `ledger_path` (40–42)
core `ledger_path(label, logs_dir)` = `logs_dir / label / "TRIALS.jsonl"`. **label 을 검증하지 않는다.** `"../x"` 나 절대경로 조각이
들어가면 `research/logs` 밖에 쓴다(Low). core `runtime.gitstate.validate_label` 은 실행 기록 label 을 `^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$`
로 검사한다. 시행 원장에는 그 검사가 없다. 지금 호출자의 label 은 모두 상수 문자열이다.

### `record_trial` (45–48)
- 중복 판정은 읽고 나서 쓰는 방식이다. 잠금이 없으므로 병렬 작업자가 같은 config 를 동시에 적으면 같은 지문 줄이 둘 생길 수 있다.
  `count_trials` 는 집합으로 세므로 N 은 틀리지 않는다(Info).
- 지문은 `default=str` 로 직렬화한다. 그래서 config 에 함수·객체(`<function f at 0x…>`)나 `set` 이 들어가면 실행마다 문자열이 달라질 수
  있다. 문자열 `set` 의 순서는 `PYTHONHASHSEED` 를 따른다. 그 경우 같은 설정이 다른 시행으로 세어져 N 이 부풀려진다. 보수적인 쪽의
  오류라 Info 다.
- 새 label 로 처음 적으면 `research/logs/<label>/` 폴더가 생긴다. 린트 규칙 (k) 는 `research/logs/<폴더>` 에 `PIPELINE.jsonl` 이
  있으라고 요구한다(`scripts/check_guardrails.py:830`, 면제 목록 `PIPELINE_LOGS_GRANDFATHER` 460행~). 그래서 파이프라인 원장 없이 새
  label 의 시행만 적으면 CI 가 빨개진다(Info — 선언을 강제하려는 의도로 보인다).

### `count_trials` / `read_trials` (51–58)
- **(Low)** 손상 줄을 조용히 건너뛴다(core 74–77행: "원장을 못 읽는 게 더 나쁘다"). 잘린 줄(쓰기 중 중단)이나 머지 충돌로 줄이 깨지면 그
  config 가 N 에서 빠진다. 줄어든 N 은 DSR 을 덜 깎는 **반보수적** 방향이다. 같은 레포의 `pipeline/gate.py:8-9` docstring 이 바로 이
  정책을 반면교사로 든다. 손상 줄 수를 함께 돌려주거나 경고하면 침묵을 피할 수 있다.
- **(Low)** CI 의 append-only 감시는 `PIPELINE.jsonl` 에만 있다. 기준 브랜치의 원장이 지금 원장의 앞부분인지 보는 검사가 그것이다
  (`scripts/check_guardrails.py:836-866`, `endswith("/PIPELINE.jsonl")`). `TRIALS.jsonl` 의 줄을 지우거나 잘라 N 을 줄여도 CI 는 잡지
  못한다. 막는 장치는 Claude 의 `Edit` 거부(`.claude/settings.json:4`)뿐이다. `sed` 나 셸 리다이렉트, 사람의 편집은 막지 못한다. 같은
  앞부분 대조를 `TRIALS.jsonl` 에도 적용할 수 있다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium(확인 필요) | `src/swing_it/diagnostics/trials.py:31-37` | `kqc run` 일회용 워크트리에서 원장 위치가 워크트리로 잡혀 sha 마다 N 이 쪼개지고, 원래 체크아웃에 남지 않는다(`KQC_RUNS_ROOT` 무시) | `KQC_RUNS_ROOT` 가 있으면 그 아래 `research/logs` |
| 2 | Low | `src/swing_it/diagnostics/trials.py:51-53` (core `stats/trials.py:74-77`) | 손상 줄을 조용히 빼고 N 을 센다. N 과소 → DSR 반보수적 | 손상 줄 수 경고·반환 |
| 3 | Low | `scripts/check_guardrails.py:836-866` | CI 의 앞부분 대조가 `PIPELINE.jsonl` 만 본다. `TRIALS.jsonl` 꼬리 삭제로 N 을 줄여도 잡지 못한다 | 같은 검사를 `TRIALS.jsonl` 에 확장 |
| 4 | Low | `src/swing_it/diagnostics/trials.py:40-42` | label 을 검증하지 않아 경로 조작 문자가 `research/logs` 밖에 쓸 수 있다 | core `validate_label` 같은 검사 |
| 5 | Info | core `stats/trials.py:46` | `default=str` 지문은 객체·set 이 든 config 에서 실행마다 달라질 수 있다(N 과대, 보수적) | config 를 원시 타입으로 제한 |

## 7. 테스트 커버리지

- `tests/test_trials_ledger.py`:
  - `test_absent_ledger_counts_zero`(24), `test_distinct_configs_each_count_once`(29).
  - `test_rerunning_the_same_config_is_not_a_new_trial`(35), `test_key_order_does_not_change_the_fingerprint`(46).
  - `test_labels_have_independent_ledgers`(52), `test_ledger_is_append_only_jsonl_next_to_the_verdict`(61).
  - `test_corrupt_lines_do_not_break_counting`(72) — 손상 줄 무시를 **의도된 동작으로 고정**한다.
- `tests/test_prop_gate.py:162-200` — `prop_gate(config=…)` 가 원장에 적고 N 을 원장에서 읽는지. `_repo_root` 를 monkeypatch 한다.
- 덮지 않는 경로: `KQC_RUNS_ROOT` 아래 실행, label 경로 조작, 동시 기록.
