# PEAD·헤지 판정 재검증 — 정정된 규약 아래에서 (부록 A A1~A4, M9)

## 사전등록 (결과 보기 전 확정 — 2026-12-07)

> **파일 위치.** 이 재검증은 새 연구다. 그런데 새 `research/logs/<연구>/` 폴더는 가드레일 린트 (k) 때문에
> `PIPELINE.jsonl` 이 있어야 하고, 그 원장은 `python -m swing_it.pipeline record` 로만 쓴다. 이 커밋 시점에는
> 아무것도 실행할 수 없었다(DB·로컬 실행 없음). 그래서 사전등록을 이 연구의 헤드라인 숫자가 나온 폴더에 둔다.
> `docs/alpha-research.md` §3.1 이 PEAD 수치의 근거로 인용하는 곳이 이 폴더의 `VERDICT.md` 다.
> 실행 세션이 `research/logs/pead_reverify/` 를 만들고, `record` 로 원장을 연다. 증거로는 이 파일과 이 커밋 SHA 를 단다.
> 결과·판정은 그 폴더에 쓴다.

> 결과를 본 뒤에는 이 문단을 고치지 않는다. 고칠 일이 생기면 아래에 `정정 RV-<n>` 문단을 새로 쓰고,
> 그때까지 본 결과를 공개한다. 바는 결과를 본 뒤 넓히지 않는다. 이 문서는 `docs/GUARDRAILS.md` §1·§6 의 순서를 따른다.

### 0. 이미 본 것 (공개)

- **정정된 팔의 결과는 아무도 보지 않았다.** A1·A3·M9 의 크기는 측정한 적이 없다(감사 부록 A "확인 필요").
- 예외가 하나 있다. **T1 의 A2 효과는 이미 봤다.** `staggered_tranche_backtest(delisting_exit=True)` 는
  2026-08-15 에 Sharpe +1.4946 → +1.4913(−0.0033)이었다(이 폴더 `VERDICT.md` §한계 1).
  그래서 T1 의 A2 단독 팔은 새 증거로 치지 않는다. 귀속 표에 숫자만 싣고, ALL 팔에는 넣는다.
- 관련해서 이미 본 숫자도 있다. 모두 다른 config·다른 회계다.
  - `features/earnings_asof.py` 의 as-of 규칙과 `avail_date` 단일 축은 2019~ 종목-일의 3.6% 에서 다르다(데이터 사실).
  - 단계 B(`research/logs/pead_optimizer/B_verified.md`)는 엄격 as-of 와 자체 회계를 썼다. 시총 21~100위
    순위 북 R 의 순 IR 은 비용 2배에서 0.550 이었고, 같은 메뉴 무작위 신호 널의 88 백분위였다. 판정은 "판단 불가"였다.
  이 정보가 기대를 기울일 수 있다는 점을 적어 둔다.

### 1. 왜 재검증하나

파일별 심층 리뷰(`docs/code_reviews/`)와 감사(`AUDIT_MASTER.md` 부록 A, §1 M9)가 규약 결함 다섯 개를 찾았다.
네 개는 게이트를 통과한 PEAD 판정과 regime·hedge 판정의 숫자를 바꿀 수 있다(A1·A2·A3·M9). 나머지 A4 는 표시 문제다.
조용한 코드 수정으로 숫자를 바꾸지 않는다. 기본값을 보존하는 스위치를 넣고, 원래 규약과 정정된 규약을 나란히 돌린다.

**결론은 비대칭이다.** 이 재검증은 기존 주장이 규약 정정을 견디는지 묻는 감사다. 새 알파를 찾지 않는다.

- 2024-01~ 봉인 구간은 이미 소모됐다(CLAUDE.md 연구 규율). regime_switch 의 손 안 댄 창(마지막 24개월)도 그 안에 있다.
- 그래서 정정 뒤에 바를 넘어도 새 증거가 되지 않는다. 판정은 **유지**와 **철회** 두 가지뿐이다.
- 기각(NO-GO)은 GO 로 바뀌지 않는다. 깨끗한 확인은 전진 모의매매뿐이다(`research/logs/pead_forward/`).

### 2. 재검증 대상

| ID | 주장 | 원 러너·함수 | 발표 숫자(참고) |
|---|---|---|---|
| T1 | PEAD 스태거드 롱온리 초과수익(폐지 포함 유니버스) | `survivorship_bias_gate.py` "full" 팔 = `staggered_backtest(**BASELINE)` | n 115, Sharpe +1.495, t +4.271, cum +1.885(2026-08-15, 무비용) |
| T2 | PEAD 개별 트레이드 게이트(분산형 베이스라인) | `pead_gate.py` → `prop_gate` + `random_entry_control` | `pead_concentrated/VERDICT.md` 의 분산형 대조(OOS n 2237, 건당 +0.0032 초과) |
| T3 | PEAD 예측력 rank-IC | `pead_rank_ic` | NW-t +5.43, 4/4 레짐(`docs/pead-strategy.md`; 만든 러너는 기록이 없다) |
| T4 | 배포형 PEAD(롱온리 + 인버스 헤지)와 국면 오프스위치 | `regime_switch.py` | always-on Sharpe 0.85, MDD −9.4%. 스위치 5개 바 중 5개 실패, NO-GO(2026-08-27) |

고정값:

- T1·T2·T3 은 `BASELINE = dict(horizon=60, step=20, top_n=40, adv_floor=20000.0)`, `START_INDEX=130`,
  `MIN_NAMES=20`, `ADV_WINDOW=20` 이다(`research/experiments/pead_refinement.py`). T3 은 `horizon=60`,
  `adv_floor=20000`, `n_regimes=4` 다.
- T4 는 `regime_switch.py` 의 사전등록 상수 그대로다. `LIQ_FLOOR=5000`, `HORIZON=21`, `COST=0.0034`,
  `MA_WINDOW=200`, `HELD_OUT_MONTHS=24`, `START_INDEX=130`.
- **데이터 끝.** 원 실행에 맞춘다. T1·T2·T3 은 `END=2026-08-14`, T4 는 `END=2026-08-26` 이다.
  가격은 `read_prices(..., end=END)`, 실적은 `read_earnings(all_versions=True, until=END)` 로 읽는다.
  둘 다 애프터마켓 오염(2026-09-14~) 앞이다.
- 데이터는 원 실행 뒤에도 바뀌었다(백필·정정 이력). 그래서 비교의 기준은 **같은 스냅숏에서 다시 돌린 기준 팔**이다.
  발표 숫자는 참고 열로만 싣는다.

### 3. 고칠 규약 — 구현을 지금 고정한다

| ID | 결함 | 정정된 규약(이 팔에서 쓰는 구현) | 적용 대상 |
|---|---|---|---|
| A1 | 스태거드가 신호일 t 의 종가에 진입한다. 신호 t 열에는 `avail_date ≤ t` 인 공시(장 마감 뒤 포함)가 들어 있다 | **t−1 까지의 정보로 정하고 t 종가에 진입한다.** `staggered_backtest(entry_lag=1)`: 신호·시총·거래대금 패널을 한 거래일 열만큼 뒤로 민다. 그래서 ADV 도 결정일을 뺀다. 가격 C 는 그대로다. T2 는 같은 지연을 `extract_trades` 의 `sig_m`·`adv` 에 건다 | T1, T2 |
| A2 | 보유 중 폐지·청산일 정지 종목을 결성 시점에 미리 뺀다(청산일 종가 존재를 적격 조건으로 씀) | 적격은 t(와 진입일 가격)로만 정한다. 청산일 가격이 없으면 마지막 관측 종가로 청산한다. T1 은 기존 `delisting_exit=True`. T2 는 `extract_trades` 의 `if np.isfinite(r)` 탈락을 같은 마지막 관측가 청산으로 바꾼다. T3·T4 는 **krx-quant-core 변경이 필요하다**(아래) | T1, T2, T3, T4 |
| A3 | 실적 신호가 `avail_date`(제출 마감일) 단일 축이다 | `features/earnings_asof.load_yoy_strict(con, codes, dates, END)` 를 **기본 인자로** 쓴다. 쓸 수 있는 첫날은 max(avail_date, 정기보고서 첫 접수일)의 다음 거래일이다. 2018Q4~ 분기는 정기보고서가 없으면 뺀다. 정정본은 알게 된 다음 거래일부터 쓰고, 같은 날 알려진 두 분기는 늦은 분기를 쓴다. 넷을 한 묶음으로 재고 나누지 않는다. 이 함수가 레포의 단일 정문이기 때문이다 | T1, T2, T3, T4 |
| M9 | 시장 대용치·국면 수준열의 ADV 하한이 당일 거래대금을 포함한다 | `universe_market_return(..., adv_exclude_today=True)`: `rolling(adv_window).mean().shift(1)`. 같은 대용치를 쓰는 헤지 시장 수익과 국면 수준열(`market_index_level`)에 함께 적용한다 | T4 |

**A2 의 엔진 변경(krx-quant-core).** `rank_tilt_backtest`·`rank_ic` 의 `ok &= isfinite(ret)`
(`backtest/crosssectional.py:90-91`, `:274-275`)는 swing-it 쪽 래퍼로 바꿀 수 없다. 가격 패널을 앞으로 채우면
진입일 결측(정지 종목)까지 낡은 가격으로 진입하게 된다. 그래서 core 에 기본값이 기존 동작인 인자를 넣는다.

- 이름은 `delisting_exit` 다(스태거드와 같은 이름·같은 의미).
- 참이면 적격 조건은 `isfinite(sig[t]) ∧ isfinite(C[t+1]) ∧ adv[t] ≥ floor` 이다.
- 청산일 종가가 없으면 t+1 이후 마지막 관측 종가로 청산한다.
- core 릴리스 뒤 swing-it `pyproject.toml` 의 `krx-quant-core==` 핀과 `uv.lock` 을 올린다. 기본 경로가 같은 숫자를 내는지
  `tests/test_parity_pead.py` 로 확인한다.
- **그 전까지 T3·T4 의 A2 팔은 VOID(엔진 미구현)다.** T3·T4 의 판정은 A2 가 들어간 ALL 팔이 나올 때까지 내지 않는다.
  A2 를 뺀 ALL 은 "중간, A2 없음"으로 표시해 보고만 한다.

**A1 이 core 의 진입 지연과 어떻게 다른가.** core 에 `entry_lag` 를 넣으면 같은 격자 t 에서 결정하고 t+1 에 진입한다.
래퍼 구현은 격자 t 에서 t−1 정보로 진입한다. 격자가 하루 밀릴 뿐 규약은 같다. **등록된 A1 팔은 래퍼 구현이다.**
나중에 core 구현이 생겨도 이 팔을 바꾸지 않는다.

**고치지 않는 것.** 아래는 이 재검증에 섞지 않는다. 섞으면 어느 정정이 숫자를 옮겼는지 가를 수 없다.

- ADV 창의 행 개수 기준과 날짜 열 기준 차이(hedge 리뷰 §5)
- 베타 워밍업 기간의 비헤지 수익(hedge #2), 합성 인버스의 변동성 감쇠(hedge #3)
- 스태거드 시총 띠의 수정주가 시총(감사 H1. BASELINE 은 시총 띠를 쓰지 않는다)
- `rank_ic` 의 하루 최소 20종목 하드코딩
- 2018Q3 이전 분기의 avail_date 대체

### 4. 팔

각 대상마다 같은 스냅숏에서 아래 팔을 돌린다. 팔은 사전등록 config 를 바꾸지 않는다. 바뀌는 것은 규약 스위치뿐이다.

| 팔 | 스위치 | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| BASE | 전부 끔(발표 규약) | ○ | ○ | ○ | ○ |
| A1 | 진입 지연 1 | ○ | ○ | 해당 없음(이미 t+1) | 해당 없음(이미 t+1) |
| A2 | 폐지 청산 | ○(이미 봄, §0) | ○ | core 뒤 | core 뒤 |
| A3 | 실적 as-of | ○ | ○ | ○ | ○ |
| M9 | ADV 당일 제외 | 해당 없음 | 해당 없음 | 해당 없음 | ○ |
| ALL | 해당하는 정정 전부 | ○ | ○ | core 뒤 | core 뒤 |

**판정은 ALL 팔 하나로만 한다.** 단독 팔은 어느 정정이 숫자를 옮겼는지 보는 귀속 자료다. 단독 팔 중 하나를 골라
판정하지 않는다.

### 5. 비용

- T1 의 스태거드 엔진은 비용을 떼지 않는다(`net == gross`, A4). 그래서 사후 차감한다.
  매 step 마다 트랜치 하나가 통째로 바뀐다고 본다(가장 오래된 트랜치를 팔고 새 트랜치를 산다). 기간당 비용은
  `(1 / n_tranches) × 왕복 비용` 이다. 겹치는 종목을 무시하므로 상한이다.
- 왕복 비용은 1배 41.5bp, 2배 83bp 다(레포 판정 기준, CLAUDE.md). BASELINE 은 n_tranches = 3 이므로
  기간당 1배 13.83bp, 2배 27.67bp 다. 무비용·1배·2배를 모두 보고한다.
- T2 는 `prop_gate` 의 비용 스윕을 그대로 쓴다. T4 는 사전등록대로 편도 34bp·68bp 다.

### 6. 보고 열

모든 표에 원 숫자(발표, 참고), 기준 재실행(BASE), 단독 팔, ALL 팔을 나란히 놓는다.

- **T1:** n, 기간당 평균 초과, 북·벤치 분해, Sharpe, t, cum, 승률, 손익비, 최악 기간을 싣는다.
  무비용·1배·2배마다 싣는다. 연도별 평균 초과와 2017~2023/2024~ 두 구간(뒤는 "오염, 증거 아님" 표시)도 싣는다.
  상위 5 기간을 뺀 평균도 싣는다.
- **T2:** 폴드별 n·평균·t 와 clean-OOS k/N, 무작위 진입 널(200회, seed 0)의 OOS 평균·p95, 손 안 댄 창 평균,
  비용 스윕, 상위 5·20 트레이드를 뺀 평균, 왜도, monster 비중을 싣는다.
- **T3:** IC 평균, NW-t, 양수 비율, 레짐 4개의 평균·t 를 싣는다.
- **T4:** always-on 헤지 북(Sharpe·MDD·NW-t)과 국면 스위치의 5개 바 숫자 전부, 회전 널 백분위를 싣는다.
  "헤지 사용" 주장은 always-on 헤지 북 숫자로 본다.
- 정정 팔마다 BASE 대비 차이를 싣는다. 같은 스냅숏에서 BASE 와 "스위치를 명시적으로 끈 호출"이 1e-9 안에서 같은지도
  확인해 적는다.

### 7. 합격 바 — 원래 게이트 바 그대로

새 바를 만들지 않는다. 원 판정이 읽힌 바를 정정된 규약에 그대로 건다. 판정은 ALL 팔에만 건다.

**PEAD(T1·T2·T3)** — `docs/GUARDRAILS.md` §2 완료 정의를 `prop_gate` 가 내는 항목으로 옮긴 것이다.

| # | 바 | 출처 |
|---|---|---|
| P1 | T1 기간 초과의 t ≥ 2.0(비용 1배 사후 차감), 비용 2배에서 평균 초과 > 0 | 발표 주장 "t ≈ 2.16~4.27", §2 "비용 2배 생존" |
| P2 | T2 clean-OOS 폴드 중 과반이 양수(k > N/2) | §2 "walk-forward 재현" |
| P3 | T2 OOS 평균 초과 > 무작위 진입 널의 OOS p95 | §2 "음성대조 > 널" |
| P4 | T2 손 안 댄 창 평균 > 0 | §2 "손 안 댄 창 생존" |
| P5 | T2 비용 스윕에서 2배 비용의 OOS 평균 > 0 | §2 "비용 2배 생존" |
| P6 | T2 상위 5·20 트레이드를 빼도 평균 > 0 | §2 "취약성 통과" |
| P7 | T3 NW-t ≥ 2.0 이고 레짐 4개 평균 IC 가 모두 양수 | 발표 주장 "4/4 레짐" |

**T4** — `regime_switch/VERDICT.md` 의 사전등록 바 5개를 그대로 쓴다(널 p90 초과, always-on 대비 Sharpe 0.95배,
비용 2배, 전·후반 부호, 손 안 댄 창).

**판정 규칙.**

1. **BASE 가 바를 넘고 ALL 도 넘는다** → "판정 유지(정정 후)". 숫자 변화는 그대로 보고한다.
2. **BASE 가 넘고 ALL 이 못 넘는다** → 그 주장을 **철회한다**. 단독 팔로 원인 정정을 짚는다.
3. **BASE 부터 못 넘는다** → "원 판정 재현 실패"로 따로 보고한다. 정정 탓으로 돌리지 않는다. 판정은 "지지되지 않음"이다.
4. **T4 는 현재 NO-GO 다.** ALL 이 바 1(널 초과)에서 계속 실패하면 NO-GO 를 유지한다. 5개를 다 넘어도 GO 로
   바꾸지 않는다(§1, 손 안 댄 창 소모). "재검증에서 바 통과, 전진 필요"로 적는다.
5. **재현 점검.** T1 BASE 의 Sharpe 가 발표 숫자 1.495 와 0.10 넘게 다르면 원인(데이터 정정·백필)을 먼저 찾아 적는다.
   T4 always-on 이 0.85 와 0.10 넘게 달라도 같다. 다만 절차와 바는 바꾸지 않는다.

**철회 시 할 일.** `docs/pead-strategy.md`, `docs/alpha-research.md` §3.1, `src/swing_it/strategies/pead.py` 모듈 설명,
`strategies/hedge.py` 모듈 설명에 정정 문단을 단다. 이 폴더와 regime_switch 의 `VERDICT.md` 는 기존 문단을 고치지 않는다.
끝에 정정 문단만 덧붙인다.

### 8. 시행 수

config 는 BASELINE·regime_switch 사전등록 하나씩이다. 팔은 규약 버전이지 config 탐색이 아니다.
그래도 T2 는 `prop_gate(config=...)` 로 팔마다 원장에 적는다. config 에 규약 스위치를 넣어 지문이 갈리게 하고,
N 이 팔 수만큼 늘게 둔다(보수적). 판정에 쓰는 DSR·t-haircut 은 그 N 으로 계산한 ALL 팔 숫자다.

### 9. 검증과 순서

1. **이 커밋** — 사전등록(결과 전).
2. **스위치 커밋**(같은 브랜치, 결과 전) — 기본값은 기존 동작이다.
   - `staggered_backtest(entry_lag=)`, `sw-pead --entry-lag`
   - `combined_signal(avail_col=, tie_col=)`, `earnings_asof.asof_known_dates`, `sw-pead --earnings-asof`
   - `universe_market_return(adv_exclude_today=)`
   - 기본값이 같은 숫자를 낸다는 시험과, 켜면 규약이 바뀐다는 시험을 함께 넣는다. A4 출력 라벨은 따로 `fix(pead)` 로 고친다.
3. **krx-quant-core** — A2 인자, 릴리스, swing-it 핀 올림(별도 PR).
4. **러너** `research/experiments/pead_reverify.py` — `docs/PIPELINE.md` 규약대로 `PIPELINE` 을 선언하고 `require_stage` 를 부른다.
   원장 `research/logs/pead_reverify/PIPELINE.jsonl` 은 `record` 로 연다.
5. **결과 커밋** `research(verdict): … (검증 전)` — 표와 차트를 결과가 나오는 즉시 올린다.
6. **검증.** `quant-reviewer` 리뷰와 `haiku-verifier` 스웜(10~20개)을 함께 띄운다. 스웜은 원 DB 로 표본 트랜치·트레이드를
   개별 재계산한다. 스웜 프롬프트에는 엔진 규약을 미리 적는다.
   - A1 팔: t−1 정보로 정하고 t 종가 진입, ADV 는 결정일 제외
   - 청산: 폐지 시 마지막 관측 종가
   - known_date: max(avail_date, 정기보고서 첫 접수일)의 다음 거래일
   - 벤치: 적격 유니버스 단순 평균
   - 데이터 끝 `END`
   CRITICAL·MAJOR 를 반영하기 전에는 결론을 보고하지 않는다.
7. **정정 커밋** `정정 RV-<n>` — 검증 반영, 판정.
