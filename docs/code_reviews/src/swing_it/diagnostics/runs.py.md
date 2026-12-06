# `src/swing_it/diagnostics/runs.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 52줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

게이트 실행 기록을 남기는 krx-quant-core `start_run` 의 얇은 래퍼다(docstring 1–11행). `prop_gate(config=...)` 가 돌 때마다
`research/runs/<label>/RUNS.jsonl` 에 다음을 남긴다.
- git sha 와 dirty 여부
- config 와 지문
- 진입일 범위
- 시행 수
- 핵심 숫자

시행 원장은 swing-it 이 쌓아 온 `research/logs` 를 그대로 이어 쓴다(`trials_dir`). 같은 config 지문이면 N 이 늘지 않으므로
`trials.record_trial` 과 겹쳐 불러도 중복 계산이 없다.

기록은 **simnode 의 git 체크아웃에서만** 남긴다. "백테스트는 simnode 에서만 돈다"는 규칙의 기록판이라, CI·개발 머신의 합성 시험은
기록 없이 통과해야 하기 때문이다. 미커밋 상태는 막지 않고 `dirty` 로 적는다(8–10행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `record_gate_run` | 함수 | `(label: str, config: dict, *, entry_range: tuple[str\|None, str\|None], result: dict[str, Any], logs_dir: Path\|str\|None=None) → str\|None`(run_id 또는 기록 안 함) | core `RunRefused`·`OOSLocked`(simnode 에서 OOS 잠금이 걸리면), `ValueError`(label 형식, core `validate_label`) | 31–52 |

비공개 헬퍼:
- `_scalars(d)` (27–28) — 값이 `bool, int, float, str, None` 인 키만 남긴다.

## 3. 데이터 흐름

- 입력(`research/experiments/prop_gate.py:276-280`): `led_label`, `config`, `entry_range`(전체 유한 트레이드의 최소·최대 진입일 문자열 앞
  10자, `prop_gate.py` 에서 계산), `logs_dir`(시행 원장 폴더), `result`(`n_total`, `primary_cost`, `cost_edge_dies`, `n_trials`).
- 처리:
  1. `socket.gethostname() != "simnode"` 면 `None`(40–41).
  2. `repo = trials._repo_root()`. `repo/.git` 이 없으면 `None`(42–44). 워크트리의 `.git` 은 파일이지만 `exists()` 는 참이다.
  3. `entry_range` 의 양끝이 모두 참이면 `DataSpec(lo[:10], hi[:10], "gate")`, 아니면 `None`(45–46).
  4. `trials_dir` = `logs_dir` 의 절대경로 또는 `trials._logs_dir(None)`(47).
  5. `with start_run(label, config, repo_root=repo, data=data, trials_dir=trials_dir, allow_dirty=True) as run: run.log_result(_scalars(result))`(48–51).
     core `start_run`(`krx_quant_core/runtime/runs.py:93-175`)이 하는 일은 다음과 같다.
     - simnode 를 재확인하고 git HEAD·dirty 를 잰다.
     - `data` 가 있으면 `oos.check` 로 OOS 잠금을 검사한다.
     - `record_trial(label, config, logs_dir=trials_dir)` 로 지문이 같으면 다시 적지 않는다.
     - `n_trials = count_trials` 를 센다.
     - `<runs_root>/<label>/RUNS.jsonl` 에 `start` 줄을 append 한다. `runs_root` 는 `KQC_RUNS_ROOT` 또는 `repo`.
     - `with` 를 빠져나올 때 `end` 줄을 append 한다(`result`, `status`, `duration_s`).
     - 줄마다 Postgres 색인 upsert 를 시도한다(`runindex.upsert`, 실패해도 무시).
- 출력: `run_id`(12자 hex) 또는 `None`. **부수효과:** `RUNS.jsonl` 에 두 줄 append, `TRIALS.jsonl` 에 0~1줄 append, (가능하면) DB 색인
  upsert. 모두 append 다. 기존 줄을 다시 쓰는 경로는 없다(core `_append` 는 `open("a")`, 85–89행). 단 OOS 최종 평가 때 core 는
  `FINAL.lock` 을 새로 만든다(`oos._write_new`, 이미 있으면 거부).

```
prop_gate(config) ─▶ record_gate_run
   hostname==simnode? ─no─▶ None
   repo/.git? ─no─▶ None
   └▶ core start_run(repo, DataSpec(entry_range,"gate"), trials_dir=research/logs, allow_dirty)
         ├ oos.check(label, start, end)   (잠금 겹치면 OOSLocked)
         ├ TRIALS.jsonl += config(새 지문일 때)
         ├ RUNS.jsonl += start{git_sha, dirty, config, fp, data, n_trials, versions, argv}
         └ RUNS.jsonl += end{status, duration_s, result=_scalars(result)}
```

## 4. 의존 관계

- import: `socket`, `pathlib`, `typing`, core `krx_quant_core.runtime.DataSpec, start_run`(19), `runtime.host.BACKTEST_HOST`(20, 값
  `"simnode"`), 내부 `. trials`(22).
- 쓰는 곳(grep):
  - `research/experiments/prop_gate.py:38,276`.
  - 시험: `tests/test_prop_gate.py:203`(simnode 흉내로 RUNS 두 줄씩 세 번, 그리고 TRIALS 가 `research/logs` 에 있고 `research/runs` 에는
    없는지), `:238`(simnode 가 아니면 `research/runs` 가 생기지 않음).
- `swing_it.diagnostics.__init__` 은 이 모듈을 재수출하지 않는다.

## 5. 함수별 심층 리뷰

### `_scalars` (27–28)
- 중첩 dict·list 를 버린다. **`numpy.int64`·`numpy.bool_` 도 버린다.** 이들은 파이썬 `int`·`bool` 의 하위 클래스가 아니다.
  `numpy.float64` 는 `float` 의 하위 클래스라 남는다. 지금 `prop_gate` 가 넘기는 값은 모두 파이썬 타입이다(`int(...)`, `float(...)`,
  `count_trials` 의 `int`). 그래서 실제로 빠지는 값은 없다(Info). 호출자가 numpy 정수를 넘기면 조용히 사라진다.

### `record_gate_run` (31–52)
- 호스트 확인이 두 겹이다. 여기서는 `None` 을 돌려주고, core `start_run` 은 `RunRefused` 를 던진다. 첫 검사가 있어 CI 에서는 예외가 나지
  않는다.
- `repo` 를 `trials._repo_root()` 로 정한다(42). 주석은 "테스트가 monkeypatch 하는 같은 함수 — 원장과 같은 레포를 본다"라고 한다.
- **(Medium, 확인 필요) `kqc run` 에서의 경로 분열.** `kqc run` 은 sha 별 일회용 워크트리에서 명령을 돌리고 `KQC_RUNS_ROOT=~/git/<repo>`
  를 넘긴다(core `runtime/cli.py:78-105`). 이때 `repo` 는 워크트리(편집 설치)가 된다. `RUNS.jsonl` 은 `KQC_RUNS_ROOT` 를 따라 원래
  체크아웃에 쌓인다. 반면 `trials_dir` 은 절대경로라 core `resolve_trials_dir` 가 그대로 쓴다(`runtime/gitstate.py:71-82`). 그래서
  `TRIALS.jsonl` 은 일회용 워크트리에 쌓인다. 그 결과 RUNS 줄의 `n_trials` 는 그 sha 워크트리 안의 시행만 센 값이 된다.
  `trials.py.md` 발견 1 과 같은 원인이다. 시험(`tests/test_prop_gate.py:213`)은 `KQC_RUNS_ROOT` 를 지운 채로만 돈다.
- **(Low, 확인 필요) 계산 뒤 거부.** `record_gate_run` 은 `prop_gate` 가 보고서를 다 만든 **뒤에** 불린다(`prop_gate.py:274-280`).
  `DataSpec` 은 OOS 를 포함한 전체 진입일 범위다. 따라서 이 label 에 `kqc oos define` 으로 OOS 잠금이 정의되어 있으면, simnode 에서는
  `oos.check` 가 `OOSLocked` 를 던져 `prop_gate` 호출 전체가 예외로 끝난다(core `oos.py:96-133`). 보고서는 버려지고, 이미 적힌 시행
  원장 줄(`prop_gate.py:176`)은 남는다. 지금 `research/runs` 에는 `catalyst_flow_swing` 하나뿐이고 OOS 정의 여부는 확인하지 않았다.
  잠금은 게이트 **앞에서** 검사하는 것이 맞다.
- `with` 블록 안에서 `log_result` 만 하므로 `start`·`end` 줄이 연달아 적힌다. `duration_s` 는 게이트 계산 시간이 아니라 0 에 가깝다
  (Info). 실행 시간을 기록하려면 계산을 `with` 안으로 옮겨야 한다.
- `entry_range` 의 `str(lo)[:10]` 은 numpy `datetime64`(`'2020-01-02T00…'`)와 `pd.Timestamp`(`'2020-01-02 00:00:00'`) 모두에서 ISO
  날짜가 된다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium(확인 필요) | `src/swing_it/diagnostics/runs.py:42,47` | `kqc run` 일회용 워크트리에서 RUNS 는 원래 체크아웃에, TRIALS 는 워크트리에 쌓인다. RUNS 의 `n_trials` 가 sha 별 부분 계수가 된다 | `KQC_RUNS_ROOT` 가 있으면 `trials_dir` 도 그 아래로 |
| 2 | Low(확인 필요) | `src/swing_it/diagnostics/runs.py:45-49` | 실행 기록이 계산 뒤에 OOS 잠금을 검사한다. 잠금이 있는 label 은 simnode 에서 보고서를 다 만든 뒤 `OOSLocked` 로 끝나고 시행 줄만 남는다 | 게이트 진입 시점에 `oos.check` |
| 3 | Info | `src/swing_it/diagnostics/runs.py:27-28` | numpy 정수·bool 결과값을 조용히 버린다 | `numbers.Number`·`np.generic` 허용 후 `.item()` |
| 4 | Info | `src/swing_it/diagnostics/runs.py:48-51` | `duration_s` 가 게이트 계산 시간을 재지 않는다(기록만 감쌈) | 문서화 또는 구조 변경 |

## 7. 테스트 커버리지

- `tests/test_prop_gate.py:203`(`test_prop_gate_writes_run_record_on_simnode_checkout`) — simnode 흉내, 임시 git 레포. `start`/`end` 쌍이 3번
  생기는지, `n_trials` 가 2 인지(같은 config 재실행), `data.start`, `result.n_total`, TRIALS 위치를 본다.
- `tests/test_prop_gate.py:238`(`test_prop_gate_off_simnode_writes_no_run_record`).
- 덮지 않는 경로: `KQC_RUNS_ROOT` 가 설정된 실행, OOS 잠금이 정의된 label, numpy 스칼라 결과값.
