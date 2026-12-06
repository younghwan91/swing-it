# `src/swing_it/diagnostics/fragility.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 26줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

취약성 진단 함수 6개를 krx-quant-core `stats.fragility` 에서 재수출한다(docstring 1–6행). 구현은 core 로 옮겼고 수치는 같다.
"여기서 다시 구현하지 말 것"이라고 적혀 있다. 렌즈는 개별 트레이드 R-멀티플 분포다. 다음 질문을 본다. 양의 기대값이 소수의 꼬리
사건에 얹혀 있는가, 상위 몇 건을 빼면 엣지가 사라지는가. 레포 CLAUDE.md 의 보고 기본 열 "상위 5 종목 제거"와 이어진다.

## 2. 공개 API

모두 core `krx_quant_core/stats/fragility.py` 의 재수출이다(10–17행, `__all__` 19–26행). 줄 번호는 core 파일 기준이다.

| 이름 | 시그니처 → 반환 | 정의(core) |
|---|---|---|
| `monster_share` | `(R, *, k=5) → float` — 상위 k 건 합 / 총합. 빈 표본이나 총합 0 이면 NaN | 29–41 |
| `max_loss_streak` | `(R, *, entry=None, loss_thr=0.0) → int` — `entry` 로 정렬 뒤 유한값만, `R ≤ loss_thr` 연속 최대 길이 | 44–60 |
| `tail_removal` | `(R, *, k=5) → dict{k, n, expectancy_full, expectancy_ex, cum_full, cum_ex}` | 63–81 |
| `median_trade` | `(R) → float` | 84–88 |
| `win_conditional` | `(R) → dict{win_rate, median_win, mean_win, max_win, median_loss}` — 손실은 `R ≤ 0` | 91–106 |
| `fragility_report` | `(R, *, entry=None, monster_k=5, tail_k=5) → dict`(위 다섯 + n) | 109–121 |

비공개 헬퍼는 없다.

## 3. 데이터 흐름

- 입력: R-멀티플 배열(또는 건당 수익), 선택 `entry`(R 과 같은 길이, 정렬 가능한 값).
- 처리: 모든 함수가 `np.isfinite` 로 거른다. `max_loss_streak` 만 **정렬한 뒤 거른다.** 그래서 `entry` 와의 1:1 대응을 유지하려면 거르지
  않은 R 을 넘겨야 한다. `gate_report.py:122` 가 그렇게 한다. `prop_gate.py:232` 는 이미 거른 R 과 그에 맞춘 진입일을 넘기므로 역시
  맞는다.
- 출력: 파이썬 스칼라와 dict. 부수효과는 없다.

```
R(+entry) ─isfinite─▶ monster_share / tail_removal / median / win_conditional
R+entry ─argsort(entry)─▶ isfinite ─▶ 연속 손실 run 길이 최대
```

## 4. 의존 관계

- import: core `krx_quant_core.stats.fragility`(10–17).
- 쓰는 곳(grep):
  - `src/swing_it/diagnostics/__init__.py:16-23`, `src/swing_it/diagnostics/gate_report.py:39`.
  - `research/experiments/prop_gate.py:37`(`fragility_report`, `monster_share`), 호출은 232–236행.
  - `research/experiments/pead_concentrated_gate.py:61`.
  - 시험: `tests/test_diagnostics_rdist.py:13`(128–185행의 monster·streak·tail·win 시험).

## 5. 함수별 심층 리뷰

재수출만 한다. core 구현에서 확인한 점(swing-it 쪽 동작에 그대로 영향을 준다):
- `monster_share` 는 총합이 음수일 때도 값을 낸다. 예를 들어 상위 합이 +3, 총합이 −1 이면 −3 이다. 부호가 뒤집힌 비율은 해석이 어렵다(Info).
  총합이 0 에 가까우면 값이 폭주한다.
- `max_loss_streak` 는 `R ≤ 0`(0R 포함)을 손실로 센다. `entry` 에 NaT·NaN 이 있으면 `argsort` 가 그것을 맨 뒤로 보낸다. 진입일이 같은
  트레이드끼리의 순서는 불안정 정렬이라 입력 순서에 따라 달라질 수 있다(Info).
- `tail_removal(k)` 는 상위 k 개를 지운다. 표본이 k 이하면 `expectancy_ex` 가 NaN 이다.
- `win_conditional` 의 손실 정의(`R ≤ 0`)는 `r_distribution.dist_shape` 의 손실(`R < 0`)과 다르다. 같은 보고서 안에서 "손실"의 경계가
  두 가지다(Info. `prop_gate` 보고서에 `distribution` 과 `fragility` 가 함께 실린다).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/diagnostics/fragility.py:10-17` (core `win_conditional`) | 손실 경계가 `fragility`(R ≤ 0)와 `r_distribution.dist_shape`(R < 0)에서 다르다. 같은 `prop_gate` 보고서에 둘 다 실린다 | 정의를 문서에 병기 |

이 파일 자체에 대한 발견은 없다.

## 7. 테스트 커버리지

- `tests/test_diagnostics_rdist.py`:
  - `test_monster_share_hand_built`(128), `test_monster_share_zero_total_is_nan`(134).
  - `test_max_loss_streak_hand_built`(141), `test_max_loss_streak_orders_by_entry`(147).
  - `test_tail_removal_flips_expectancy`(157), `test_win_conditional_fields`(166), `test_gate_report_fragility_report_shape`(217).
- 덮지 않는 경로: 음수 총합의 `monster_share`, 동일 진입일 정렬.
