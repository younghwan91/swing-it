# `src/swing_it/diagnostics/r_distribution.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 210줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

**개별 트레이드 = 표본**이라는 렌즈로 R-멀티플 분포의 모양을 잰다(docstring 1–19행). 이 모듈은 "엣지 = 모든 신호의 평균" 대신
다음 질문을 본다. 손절이 왼꼬리를 −1R 에서 자르는가, 선별과 승자 태우기가 오른꼬리를 두껍게 하는가. 복리·사이징·포트폴리오 프레이밍은
다루지 않는다. 판정은 "분포 모양이 TRAIN·OOS 둘 다에서 같은 방향으로 굽는가"로 하고, 한 경로의 극값으로 하지 않는다(12–14행).
레포 CLAUDE.md 의 "보고·선택은 승률이 아니라 손익비·기대값으로"와 "거래별 R 분포로 본다"가 이 모듈의 설계 근거다.

입력은 순수 배열(수익, 진입일, 확신 피처, 손절폭)뿐이다. `research/` 를 import 하지 않는다. 원본은 `research/distribution.py` 의 print
기반 함수였고, dict 반환으로 일반화했다(17–18행).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `NAN` | 상수 `float` | `nan` | — | 25 |
| `r_multiples` | 함수 | `(ret: np.ndarray, stop: float) → np.ndarray` — 유한 수익만 남겨 `/stop` | — (stop=0 이면 inf·nan) | 28–35 |
| `dist_shape` | 함수 | `(R, *, left_tail: float=-0.9, right_tails: tuple[float,...]=(3.0,5.0,10.0)) → dict` | — | 38–79 |
| `selection_curve` | 함수 | `(R, feature, *, fracs=(1.0,0.5,0.3,0.1), tail=3.0, min_n=5) → list[dict]` | 길이가 다르면 브로드캐스트 `ValueError` | 82–120 |
| `conviction_analysis` | 함수 | `(feature, R, entry, *, train_hi: str, nq=5, tail=3.0, min_per_q=5) → dict` | 길이가 다르면 `IndexError`. 비교할 수 없는 `entry` 타입이면 `TypeError` | 123–172 |
| `hold_curve` | 함수 | `(results: dict, *, right_tails=(3.0,5.0), top_frac=0.10, time_reason=0) → list[dict]` | `KeyError`(`"R"` 없음), 길이가 다르면 `IndexError` | 175–210 |

비공개 헬퍼는 없다.

## 3. 데이터 흐름

- 입력: 호출자 배열. 대표 호출자 `research/experiments/prop_gate.py` 는 `ret`(건당 순수익, 소수)에서 비용 `c` 를 빼고 `stop`(하드손절 폭,
  소수)으로 나눈다(`prop_gate.py:198`, `:229`). `entry` 는 ISO 날짜 문자열 배열이다(`tests/test_prop_gate.py` 픽스처는
  `"2023-MM-15"`).
- 처리:
  1. `r_multiples`: `ret[isfinite]` → `/stop`. **정렬이 깨진다.** 비유한 값을 뺀 뒤라 원래 위치와 1:1 대응하지 않는다.
     `prop_gate` 는 진입일을 `entry[oos_mask & fin_all]` 로 따로 맞춘다(`prop_gate.py:230`).
  2. `dist_shape`: 유한값만 쓴다. 기대값, 승률, 손익비, 왜도(모집단), 왼꼬리 빈도, 평균 손실, 양수익 총량, 오른꼬리 빈도·점유를 낸다.
  3. `selection_curve`: (R, feature) 둘 다 유한한 행만 쓴다. feature 내림차순 상위 k 를 frac 마다 고른다.
  4. `conviction_analysis`: `entry < train_hi` 로 TRAIN 과 OOS 를 나눈다. 그룹별 분위 경계로 버킷을 매기고, 분위별 기대값과 꼬리 빈도를
     낸 뒤 최상위와 최하위 분위를 비교한다.
  5. `hold_curve`: 보유 상한마다 (이미 필터된) R 과 청산 사유를 받아 기대값, 상위 점유, 꼬리 빈도, 시간 청산 비중을 낸다.
- 출력: dict 또는 dict 목록. 모든 값은 파이썬 `float`·`int`·`None`. 부수효과는 없다.

```
ret(건당 수익) ─r_multiples(/stop, 비유한 제거)─▶ R ─┬▶ dist_shape ─▶ {n, E[R], 승률, 손익비, 왜도, 꼬리…}
                                                    ├▶ selection_curve(+feature) ─▶ [frac별 E[R]·꼬리]
                          (feature, R, entry) ──────┼▶ conviction_analysis(train_hi) ─▶ {train/oos 분위, 단조?, verdict}
              {hold: {R, reason}} ──────────────────┘▶ hold_curve ─▶ [hold별 E[R]·top_share·freq_ge·time_exit_share]
```

## 4. 의존 관계

- import: `numpy` 만 쓴다.
- 쓰는 곳(grep):
  - `src/swing_it/diagnostics/__init__.py:32-38`(재수출).
  - `research/experiments/prop_gate.py:41`(`dist_shape`, `r_multiples`), 호출은 198, 229, 231, 240, 245행.
  - `research/experiments/pead_concentrated_gate.py:62,185`(`dist_shape`).
  - `research/experiments/contrarian_distribution.py:24`, 호출은 89–90, 106–108, 111–112, 122행.
  - `scripts/make_research_figures.py:202,205`(`conviction_analysis`).
  - 시험: `tests/test_diagnostics_rdist.py:13`.

## 5. 함수별 심층 리뷰

### `r_multiples` (28–35)
- `stop` 을 검증하지 않는다. 0 이면 `inf`·`nan`, 음수면 부호가 뒤집힌다(Info). docstring 은 "양수 소수"라고 적었다.
- 비유한 값을 버린 뒤 돌려준다. 그래서 같은 길이의 `entry`·`feature` 와 다시 짝지을 수 없다. 짝지으려면 호출자가 유한 마스크를 따로
  적용해야 한다. `contrarian_distribution.py` 는 `R_all` 을 따로 만들어 쓴다.

### `dist_shape` (38–79)
- 빈 입력이면 NaN 사전을 돌려준다. 단 `pos_mass` 는 0.0 이다(55–59).
- `payoff` = 평균 이익 / |평균 손실|. 이익이나 손실 중 하나가 없으면 NaN 이다(72). 0R 트레이드는 이익에도 손실에도 들지 않는다.
- `avg_loss_R` 은 손실이 없으면 **0.0** 이다(76). `payoff` 는 같은 경우 NaN 이다. 표지값이 서로 다르다(Info).
- `left_tail_share` 는 이름과 달리 **질량**이 아니라 `R ≤ left_tail` 인 트레이드의 **빈도**다(75). docstring(48행)은 "질량 비중"이라고
  쓴다(Info).
- 오른꼬리 `share` = Σ(R ≥ thr) / Σ(R > 0) 이다. `pos_mass ≤ 0` 이면 0.0 이다(66). `thr` 가 0 이하이면 음수 R 도 분자에 들어가지만,
  기본값은 모두 양수다.
- **(Low)** 왜도는 `std > 0` 정확 비교로 보호한다(73). `[0.3]*n` 같은 상수열은 반올림 잔차 때문에 std 가 1e-17 수준으로 양수가 된다.
  그러면 NaN 이 아니라 ±1 근처의 의미 없는 값이 나온다. core `deflated_sharpe_from_sample` 은 같은 결함을 `std < 1e-12` 로
  고쳤다(`gate_report.py:30-31` 주석). 이 함수에는 반영되지 않았다.

### `selection_curve` (82–120)
- `k = min(len(R), max(min_n, int(len(R)*frac)))`(106). 표본이 `min_n` 보다 작으면 모든 frac 가 같은 k = len(R) 이 되어 같은 행이
  반복된다. 결과에 `n` 이 있어 읽을 수는 있다.
- `np.argsort(feature)[::-1]`(103)는 기본 quicksort(불안정)다. 경계에 동점이 있으면 어느 트레이드가 상위 k 에 드는지가 입력 순서에
  따라 정해진다(Info).
- 빈 입력이면 k = 0 이 되어 `sel` 이 빈 배열이다. 그때 NaN 과 0.0 을 돌려준다. 0 나누기는 없다(`pos > 0` 확인, 117).

### `conviction_analysis` (123–172)
- TRAIN 과 OOS 는 `entry < train_hi` 로 나눈다(147). ISO 문자열 배열과 문자열 `train_hi` 의 사전순 비교는 날짜 순서와 같다.
- **(Low)** 결측 진입일의 분류. `datetime64` 의 NaT 는 `NaT < x` 가 False 라 **OOS 로** 들어간다(149의 `~train_m`). 빈 문자열은
  `"" < "2024-…"` 가 True 라 TRAIN 으로 들어간다. 객체 배열에 `None` 이 섞이면 `TypeError` 다. 날짜가 없는 행이 조용히 OOS 에 섞여도
  결과에는 표시되지 않는다.
- **(Low)** 분위 경계는 그룹마다 따로 계산한다(157). OOS 분위 경계도 OOS 표본 자체에서 뽑는다. docstring(133행)은 "a-priori 예측력"을
  말하지만, OOS 버킷 경계는 진입 시점에 알 수 없는 OOS 피처 분포를 쓴다. 순위 비교(최상위 대 최하위)라 영향은 작다. 엄밀히 하려면
  TRAIN 경계를 OOS 에 적용한 변형을 함께 보고한다.
- `np.digitize(f, qs[1:-1])` 에 `clip(0, nq-1)` 을 건다(158). 피처가 이산적이라 분위 경계가 겹치면 일부 버킷이 비고, 버킷 크기가
  고르지 않다. 빈 버킷의 기대값은 NaN 이다. 그런 그룹의 단조 비교는 `NaN > x` = False 가 되어 "unstable" 로 판정된다(Info).
- "monotonic" 이라는 이름과 달리 비교는 **양 끝 분위만** 한다(168–169). 중간 분위의 역전은 보지 않는다(Info. docstring 은
  "Q_nq > Q_1"이라고 정확히 적었다).
- `verdict` 는 서술 라벨이다. 배포 PASS/FAIL 이 아님을 docstring 이 명시한다(138–139).

### `hold_curve` (175–210)
- `sorted(results)` 로 hold 키 오름차순(192). 키끼리 비교할 수 있어야 한다.
- `top_share` = 상위 `max(1, int(n*top_frac))` 건의 합 / Σ(R > 0)(198, 202). 상위 k 안에 음수가 섞이는 경우(승자가 k 개보다 적은 경우)
  분자가 줄어든다. 정의상 맞다.
- `reason` 은 `fin` 마스크로 R 과 같이 거른다(207). 길이가 다르면 `IndexError` 다.
- `time_reason=0` 기본값은 시뮬레이터의 사유 코드에 의존한다. 이 레포의 원칙은 "시간 손절 금지"(레포 CLAUDE.md)다. 이 지표는 시간 청산이
  얼마나 섞였는지 **보는** 용도이고 권장이 아니다(Info).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/diagnostics/r_distribution.py:147-149` | NaT 진입일은 OOS 로, 빈 문자열은 TRAIN 으로 조용히 분류된다 | 결측 진입일을 거부하거나 별도로 센다 |
| 2 | Low | `src/swing_it/diagnostics/r_distribution.py:157` | OOS 분위 경계를 OOS 표본 자체에서 뽑는다. "a-priori" 서술과 어긋난다 | TRAIN 경계를 OOS 에 적용한 변형을 병기 |
| 3 | Low | `src/swing_it/diagnostics/r_distribution.py:73` | 왜도 퇴화 판정이 `std > 0` 정확 비교라 상수열에서 의미 없는 값이 나온다. core 는 `< 1e-12` 로 고쳤다 | 같은 문턱 적용 |
| 4 | Info | `src/swing_it/diagnostics/r_distribution.py:75` | `left_tail_share` 는 질량이 아니라 빈도다. docstring 48행과 다르다 | 문서 정정 |
| 5 | Info | `src/swing_it/diagnostics/r_distribution.py:72,76` | 손실이 없을 때 `payoff`=NaN, `avg_loss_R`=0.0 으로 표지값이 다르다 | 하나로 통일 |
| 6 | Info | `src/swing_it/diagnostics/r_distribution.py:35` | `stop` 을 검증하지 않는다(0·음수) | `stop > 0` 확인 |

## 7. 테스트 커버리지

- `tests/test_diagnostics_rdist.py`:
  - `test_r_multiples_scales_by_stop`(30), `test_r_multiples_drops_nonfinite`(37).
  - `test_dist_shape_right_tail_share_sums_correctly`(44), `test_dist_shape_empty_is_nan_safe`(60).
  - `test_selection_curve_bends_with_feature`(68).
  - `test_conviction_analysis_train_oos_and_verdict`(84), `test_conviction_analysis_too_few_is_none`(100).
  - `test_hold_curve_generic_arrays`(111).
- 덮지 않는 경로: 결측 진입일, 이산 피처의 빈 분위, 상수열 왜도, `stop ≤ 0`, `selection_curve` 의 동점 경계.
