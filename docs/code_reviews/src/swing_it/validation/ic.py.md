# `src/swing_it/validation/ic.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 157줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

파이프라인 **4단계(알파 검증)** 함수 모음이다(`src/swing_it/pipeline/stages.py:65-67`). 일별 순위 IC, 일별 평균 IC, 분위 초과수익,
IC 요약(Newey-West t·비겹침 ICIR), IC 순열 널, 폴드 IC 를 계산한다. 합격 바는 없다(1줄, GUARDRAILS §8 "리포터-not-판정기").

독스트링이 밝힌 설계 판단:
- **순위 IC 는 평균 정보량을 과대 표시한다**(3~4줄, ML S2 실측: 순위 .041 대 평균 .014). 순위는 꼬리를 지우는데 롱온리는 평균만 수확한다.
  그래서 순위 IC 만 보고하지 않는다. `daily_mean_ic` 와 `quintile_excess` 의 Q5−U, 2배 왕복 비용을 함께 보고한다.
- **폐지의 한계**(6줄): 창 안에서 가격이 끊긴 종목은 마지막 관측 종가로 잰다. 폐지 뒤 수익을 0% 로 치는 것이고, 정리매매·상장폐지 손실은
  들어가지 않는다.

적격 집합은 "U_t 없는 M0 의 시총 순위 띠"(PO-6)다. `features.universe.rank_band_eligible` 에 `in_u` 를 전부 True 로 넘긴다(37, 39줄).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `IC_CLIP` | 상수 | `(0.0, 0.10)` | — | 19 |
| `MIN_NAMES` | 상수 | `20` | — | 20 |
| `WINSOR` | 상수 | `(0.01, 0.99)` 날짜별 횡단면 분위 | — | 21 |
| `N_IC_PERM` | 상수 | `300` | — | 22 |
| `daily_rank_ic` | 함수 | `(close, adv, cap, sig, lo: int, hi: int, h: int, *, adv_floor: float=RANK_BAND_ADV_FLOOR, cap_rank: tuple[int,int]=RANK_BAND) → (ndarray[int] days, ndarray ics)` | `ValueError`(lo<0, h<1) | 54 |
| `daily_mean_ic` | 함수 | 같은 인자 → `dict{days, ic, ic_winsor}` | 같음 | 69 |
| `quintile_excess` | 함수 | 같은 인자 → `dict{days, q5_mean, q1_mean, q5_winsor, q1_winsor, q5_median, q1_median}` | 같음 | 83 |
| `ic_summary` | 함수 | `(days: ndarray, ics: ndarray, h: int) → dict{n_days, mean, nw_t, icir_nonoverlap, n_nonoverlap}` | `ValueError`(h<1, 길이 불일치) | 102 |
| `ic_permutation_null` | 함수 | `(close, adv, cap, sig, lo, hi, h, *, n: int=N_IC_PERM, adv_floor, cap_rank, seed_key: str="ic-perm") → dict{rank: ndarray(n), mean: ndarray(n)}` | 같음 | 121 |
| `fold_ic` | 함수 | `(days: ndarray, ics: ndarray, fold_start: int, h: int, *, clip: tuple=IC_CLIP, detail: bool=False) → float \| dict{ic, raw, n}` | `ValueError`(h<1) | 145 |

비공개:
- `_check_window(lo, h)` (25줄) — `lo<0`(음수 번호는 패널 끝을 가리킨다)·`h<1` 거부.
- `_labelled_days(close, adv, cap, sig, lo, hi, h, adv_floor, cap_rank)` (32줄) — 날짜마다 `(t, 적격 행 번호, 라벨 수익)` 을 내는 생성기.
- `_corr(a, b)` (46줄) — 표준편차 0 이면 NaN, 아니면 Pearson.
- `_winsor(x)` (50줄) — 1·99 분위 클립.

## 3. 데이터 흐름

**입력**
- 모두 `(종목 N × 날짜 D)` float 배열이다. `close`: 종가(분할조정, 원). `adv`: 20일 평균 거래대금(백만원). `cap`: 시총(원, as-of 주식수가 없으면 NaN).
  `sig`: 신호. 실제 호출자 `research/experiments/pead_optimizer_b.py:524` 는 이음매 가드를 건 `xi.close`·`xi.cap` 을 넘긴다(510줄 독스트링).
- `lo`, `hi`: 신호일 번호 범위. **`hi` 는 포함**이다(38줄 `range(lo, min(hi, nD-h-2) + 1)`). 호출자는 `len(dates) - 1` 을 넘긴다
  (`examples/pipeline_rank_book.py:87`, `pead_optimizer_b.py:524`).
- `h`: 라벨 보유 거래일.

**처리**
1. `_labelled_days`(32~43줄):
   - `cff = ffill_axis1(close)`: 날짜 방향 앞 채우기(앞머리 NaN 유지, `engine/panels.py:46-51`).
   - `t` 마다 `el = rank_band_eligible(t, sig, adv, cap, allu, …)`: 신호 유한 ∧ ADV ≥ 하한 ∧ 시총 유한, 시총 내림차순 `[lo:hi]` 띠.
   - 라벨 `ret = cff[el, t+1+h] / close[el, t+1] − 1`(40줄). 진입 기준은 **t+1 종가**(원 값, 결측이면 NaN → 제외)이고, 청산 기준은 t+1+h 의
     앞 채운 종가다(그날 결측이면 마지막 관측 종가, 폐지 반영 방식).
   - 유한 라벨이 `MIN_NAMES`(20) 이상인 날만 낸다.
   - `t` 상한 `nD−h−2` 는 `t+1+h ≤ nD−1` 을 보장한다.
2. `daily_rank_ic`(54~66줄): Spearman(rank-rank Pearson). NaN 인 날은 버린다.
3. `daily_mean_ic`(69~80줄): rank(신호) 대 원수익 Pearson, 그리고 수익을 날마다 1·99 분위로 윈저한 Pearson.
4. `quintile_excess`(83~99줄): 신호 stable argsort, `k = n//5` 로 상·하위 k 를 고르고, 그날 적격 전체 평균 대비 차이(평균·윈저 평균·중앙값)를 구한다.
5. `ic_summary`(102~118줄): 앞에서부터 `h` 거래일 이상 떨어진 날만 남겨 비겹침 ICIR(평균/표준편차, 연환산 없음)을 구하고, 전체 일별 IC 에 대해
   Newey-West t(lag = h)를 구한다.
6. `ic_permutation_null`(121~142줄): 적격·라벨은 진짜 신호로 한 번 계산해 둔다(127줄). `r` 마다 `keyed_rng(seed_key, r).permutation(N)` 으로
   **전체 종목 행**을 섞고, 적격 행 `el` 에 다른 종목의 신호 `sig[pi[el], t]` 를 붙인다. 유한한 것만 남겨 20개 이상이면 순위·평균 IC 를 계산한다.
   그 날들의 평균이 널 표본 하나다.
7. `fold_ic`(145~157줄): `days <= fold_start − (h+2)` 인 일별 IC 만 누적 평균하고(라벨 겹침 퍼지), `clip` 범위로 자른다. 표본이 없으면 0.0 이다.

**출력**
- 일별 함수: 날짜 번호 배열(int)과 값 배열(float). 요약: 스칼라 dict. 널: 길이 n 배열 2개. 폴드 IC: float 또는 dict.
- 부수효과 없음(난수는 키 기반 결정적).

```
close, adv, cap, sig (N×D)
   │ cff = ffill_axis1(close)
   │ for t in [lo, min(hi, D−h−2)]:
   │    el = rank_band_eligible(t, …, in_u=전부)     (ADV≥200억 ∧ 시총 21~100위)
   │    ret = cff[el,t+1+h]/close[el,t+1] − 1          (t 신호 → t+1 종가 진입, h일 보유)
   │    finite ≥ 20 인 날만
   ▼
(t, el, ret) ─┬─ daily_rank_ic  : Spearman
              ├─ daily_mean_ic  : rank(sig) vs ret / winsor(ret)
              ├─ quintile_excess: Q5−U, Q1−U (mean / winsor / median)
              └─ ic_permutation_null: sig 행 순열(r마다 keyed_rng) → 널 분포
days, ics ─┬─ ic_summary : mean, NW t(lag h), 비겹침 ICIR
           └─ fold_ic    : days ≤ fold_start−(h+2) 누적 평균 → clip[0, .10]
```

## 4. 의존 관계

- import: `numpy`, `scipy.stats`, 내부 `swing_it.engine.metrics.newey_west_t`(실체는 `krx_quant_core.stats.metrics:73`),
  `swing_it.engine.panels.ffill_axis1`, `swing_it.features.universe`(`RANK_BAND`, `RANK_BAND_ADV_FLOOR`, `rank_band_eligible`),
  `swing_it.validation.keys.keyed_rng`.
- 이 파일을 쓰는 곳(grep `validation.ic`, 9건):
  - `research/experiments/pead_optimizer_b.py:62` — `IC_CLIP`, `daily_rank_ic`(524줄), `fold_ic`(525줄)
  - `examples/pipeline_rank_book.py:30` — `daily_rank_ic`(87줄), `fold_ic`(89줄)
  - `src/swing_it/pipeline/stages.py:65-67` — 4단계 등록(문자열)
  - `src/swing_it/book/nulls.py:1` — 독스트링 참조
  - 테스트: `tests/test_ic_validation.py:9`, `tests/test_pead_optimizer_book_golden.py:32`, `tests/test_book_units.py:30`

## 5. 함수별 심층 리뷰

### `_labelled_days` (32~43줄)
- **라벨 시점**: 신호 `t`(t 종가까지 정보) → `t+1` 종가 진입 → `t+1+h` 종가. 신호 다음 날 시가 진입하는 엔진 규약보다 하루 치 시가→종가 수익을
  건너뛴다. 미래 정보는 없다. 다만 북(시가 체결)과 라벨이 정확히 같지는 않다. IC 와 북 성과의 비교에서 이 차이를 기억해야 한다.
- **적격 시점**: `adv[:,t]`·`cap[:,t]`·`sig[:,t]` 모두 t 시점이다. 입력이 t 종가 as-of 로 만들어졌다면 PIT 다.
- **폐지·정지**: 분모 `close[el, t+1]` 은 앞 채움 없이 원 값이다. t+1 에 거래가 없으면 그 종목은 그날 표본에서 빠진다. 분자는 앞 채움이다.
  `t+1+h` 이전에 시세가 끊기면 마지막 종가로 잰다(폐지 손실 0%). 독스트링 6줄과 `daily_rank_ic` 독스트링 58줄(PO-7 MINOR 2)이 이를 밝힌다.
  정리매매 급락이 일봉에 남아 있으면 그 종가가 마지막 관측이 되므로 일부는 반영된다.
- **`hi` 포함 의미(발견 #3)**: 함수명·독스트링 어디에도 `hi` 가 포함 경계라는 말이 없다. 다른 검증 모듈(`walkforward`, `optimization`)은 `[lo, hi)`
  반열림 관례다. 호출자가 반열림으로 생각하고 폴드 경계 번호를 넘기면 하루가 더 들어간다. 현재 두 호출자는 `len(dates)−1` 을 넘겨 문제가 없다.
- **오염 구간**: 라벨은 종가로 계산한다. 2026-09-14 이후 종가는 애프터마켓 오염이다(`CLAUDE.md`). 이 함수는 날짜를 모른다(배열 번호만 받는다).
  호출자가 패널을 `end < 2026-09-14` 로 잘라야 한다(발견 #4).
- `lo` 에 `None` 을 넘기면 `_check_window` 는 통과하지만 `range(None, …)` 에서 `TypeError` 다. 시그니처가 `int` 라 실사용 문제는 아니다.

### `daily_rank_ic` (54~66줄), `daily_mean_ic` (69~80줄)
- 같은 `_labelled_days` 를 쓰므로 표본이 같다(71줄 "표본은 daily_rank_ic 와 같다"). 단 `daily_mean_ic` 는 원수익 IC 가 NaN 인 날을 빼고, 그날의
  윈저 IC 는 NaN 이어도 넣는다(76~79줄). 원수익 표준편차가 0 인데 윈저 수익 표준편차가 양수일 수는 없으므로 실질 차이는 없다.
- 순위 IC 는 신호 동률을 평균 순위로 처리한다(`scipy.stats.rankdata` 기본 average). 문제없다.
- 테스트 `test_one_outlier_lifts_mean_ic_but_not_rank_ic_or_its_winsorized_twin`(`tests/test_ic_validation.py:30`)이 독스트링의 핵심 주장(평균 IC 는
  꼬리에 민감, 순위·윈저는 둔감)을 고정한다.

### `quintile_excess` (83~99줄)
- `k = ret.size // 5`. `MIN_NAMES=20` 이라 k ≥ 4 다.
- **동률 처리(발견 #5)**: `np.argsort(sig, kind="stable")` 이므로 신호 동률은 `el` 순서(= 시총 내림차순)로 갈린다. 이산 신호(예: 0/1 플래그)에서는
  Q5·Q1 구성원이 시총 순서로 정해져 사이즈 기울기가 섞인다. 연속 신호(YoY)에서는 영향이 작다.
- 비교 기준 U 는 그날 적격 전체(Q5 포함)다. Q5−U 는 Q5−(나머지)보다 작게 나온다(관례 선택).

### `ic_summary` (102~118줄)
- 비겹침 선택: 직전에 고른 날과 `h` 이상 떨어진 날만 고른다. 라벨 t 는 `C[t+1]→C[t+1+h]` 이고 라벨 `t+h` 는 `C[t+1+h]→…` 이므로 수익 구간이
  겹치지 않는다. 정확하다.
- `newey_west_t(ics, h)` 는 **관측 순번** 기준 lag 이다. `days` 에 빈 날(적격 20개 미만으로 빠진 날)이 있으면 lag h 관측이 h 거래일보다 긴 간격을
  덮는다. 자기상관을 약간 과대 보정하는 방향(t 보수적)이라 위험하지 않다.
- 빈 입력 → NaN 과 0 을 담은 dict. 테스트 `test_ic_summary_on_too_few_days_is_nan_not_a_number`(75줄)가 고정한다.

### `ic_permutation_null` (121~142줄)
- **순열 대상**: `permutation(sig.shape[0])` 는 적격 집합이 아니라 **전 종목 행**을 섞는다(130줄). 적격 행 `el` 에 붙는 신호는 적격 밖 종목(띠 밖,
  ADV 미달, 신호 NaN 종목)에서도 온다. 순위 상관만 보므로 신호 분포 차이는 문제가 아니다. 그러나 신호가 NaN 인 종목에서 오면 그 행이 빠진다
  (134줄). 그러면 (a) 그날 표본이 진짜 IC 보다 작고, (b) 20개 미만이면 그날이 통째로 빠진다(135~136줄). 신호가 듬성한(대부분 NaN) 사건형 신호에서는
  널의 날짜 집합·표본 크기가 진짜 IC 와 크게 달라진다. 극단적으로는 모든 날이 빠져 널이 NaN 배열이 된다. PEAD YoY 처럼 대부분 종목에 값이 있는
  신호에서는 영향이 작다(발견 #2).
- **같은 π 를 모든 날에 쓴다**: 한 종목이 모든 날 같은 기증 종목의 신호를 받는다. 신호의 시계열 지속성이 보존된다. 일별로 독립 순열하는 것보다
  올바른 널이다(지속 신호의 IC 평균 분산을 보존).
- 독스트링 125줄: π 는 신호의 베타·변동성·사이즈 상관을 지운다. 기울기가 있는 신호는 이 널을 그냥 넘는다. 팩터 회귀와 함께 써야 한다.
  `CLAUDE.md` 의 "널 = 같은 메뉴의 무작위 설정" 원칙에서 이 순열 널은 보조 지표라는 뜻이다.
- 시드: `keyed_rng(seed_key, r)` 이므로 호출 순서·작업자 수와 무관하다. 테스트 `test_ic_null_does_not_depend_on_call_order`(122줄)가 고정한다.
- 비용: `n × 날짜 수` 번 `rankdata` 를 한다(300 × 수천 일). 느리지만 정확성 문제는 아니다.

### `fold_ic` (145~157줄)
- **퍼지 정확성**: 라벨 t 는 `t+1+h` 종가에 확정된다. 폴드 시작일 `fold_start` 의 결정은 그 전날 종가까지의 정보를 쓴다고 보면
  `t+1+h ≤ fold_start−1`, 즉 `t ≤ fold_start−h−2` 이어야 한다. 153줄과 일치한다. 테스트 `test_fold_ic_purges_the_label_window_and_clips`
  (`tests/test_book_units.py:243`)가 고정한다.
- 누적(expanding) 평균이다. 패널 시작부터 모든 과거 IC 를 쓴다.
- 클립 `[0, 0.10]`: 음수 IC 는 0 이 된다(Grinold α 가 음이 되지 않게). 표본 없음도 0.0 이다. `detail=True` 면 둘을 구분할 수 있다(150줄).
  테스트 `test_fold_ic_detail_shows_what_clipping_hid`(`tests/test_ic_validation.py:94`).
- 독스트링 149줄 경고: 순위 IC 를 Grinold α 입력으로 쓰면 α 가 과대다. 실제 호출자 두 곳은 모두 `daily_rank_ic` 결과를 넣는다
  (`examples/pipeline_rank_book.py:87-89`, `research/experiments/pead_optimizer_b.py:524-525`). 단계 B 재현 경로이므로 사전등록대로지만,
  모듈 스스로 경고한 과대 α 경로가 표준 예제에 남아 있다(발견 #1).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/validation/ic.py:3-4, 149` | 모듈은 "순위 IC 는 평균 정보량을 과대 표시(.041 대 .014)"하고 "순위 IC 를 α 입력으로 쓰면 과대 α"라고 경고하지만, 표준 예제(`examples/pipeline_rank_book.py:87-89`)와 단계 B 러너(`research/experiments/pead_optimizer_b.py:524-525`)는 `daily_rank_ic → fold_ic` 로 α 크기를 정한다. 단계 B 는 사전등록 재현이라 정당하지만, 새 연구가 예제를 따라 하면 과대 α 를 물려받는다. | 예제에 "재현 경로, 새 연구는 `daily_mean_ic` 기반 `fold_ic`"를 주석으로 적거나, `fold_ic` 에 IC 종류 인자를 받아 보고서에 남긴다. |
| 2 | Low | `src/swing_it/validation/ic.py:130-136` | 순열 널이 전 종목 행을 섞어, 신호 NaN 종목에서 온 행이 빠지고 20개 미만 날은 통째로 빠진다. 듬성한 신호에서는 널의 날짜 집합·표본 크기가 진짜 IC 와 달라 비교가 어긋난다. | 순열을 그날 신호가 유한한 종목 안으로 제한하거나(지속성을 위해 종목 집합 고정 순열), 널이 쓴 날짜 수를 함께 반환한다. |
| 3 | Low | `src/swing_it/validation/ic.py:38` | `hi` 가 **포함** 경계인데 독스트링에 없다. 검증 패키지의 다른 함수는 `[lo, hi)` 관례다. | 독스트링에 "`hi` 포함"을 적거나 인자 이름을 `hi_incl` 로 바꾼다. |
| 4 | Info | `src/swing_it/validation/ic.py:40` | 라벨이 종가 기반이라 2026-09-14 이후 애프터마켓 오염 종가가 들어갈 수 있다. 함수는 날짜를 모른다. | 독스트링에 "패널은 2026-09-14 전에서 끝나야 한다"를 적는다(파이프라인 경로는 core 가 거부). |
| 5 | Info | `src/swing_it/validation/ic.py:90` | `quintile_excess` 의 동률이 `el` 순서(시총 내림차순)로 갈려, 이산 신호에서 분위 구성에 사이즈 기울기가 섞인다. | 동률을 무작위(키 기반) 또는 평균 처리로 깬다. |

## 7. 테스트 커버리지

`tests/test_ic_validation.py`(127줄, 합성 패널 N=50):
- `test_one_outlier_lifts_mean_ic_but_not_rank_ic_or_its_winsorized_twin`(30줄): 평균·순위·윈저 IC 의 꼬리 민감도.
- `test_quintile_excess_by_hand`(45줄): Q5−U·Q1−U 손계산.
- `test_ic_summary_uses_lag_h_and_drops_overlapping_days`(63줄): NW lag 와 비겹침 선택(`swing_it.diagnostics.hac.nw_t_rows` 대조).
- `test_ic_summary_on_too_few_days_is_nan_not_a_number`(75줄).
- `test_bad_window_arguments_are_refused`(89줄): `lo<0`, `h<1`, 길이 불일치.
- `test_fold_ic_detail_shows_what_clipping_hid`(94줄).
- `test_ic_null_is_centred_on_zero_and_a_real_signal_sits_above_it`(110줄), `test_ic_null_does_not_depend_on_call_order`(122줄).

`tests/test_book_units.py:243` `test_fold_ic_purges_the_label_window_and_clips` — 퍼지 경계·클립.
`tests/test_pead_optimizer_book_golden.py:32` — 단계 B 골든 재현에서 `daily_rank_ic`·`fold_ic`.

덮지 않는 경로:
- 폐지(창 중간 시세 끊김) 종목의 라벨이 마지막 종가로 계산되는 동작.
- 신호가 듬성할 때 순열 널의 날짜 탈락(발견 #2).
- `hi` 가 `nD−h−2` 보다 작을 때의 포함 경계(발견 #3).
