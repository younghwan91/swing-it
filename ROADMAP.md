# ROADMAP — 감사 뒤 남은 작업

> 기준 커밋 `ef9019c`(main, 2026-12-07). 표의 `path:line` 은 이 커밋 기준이다. 감사 원문(`AUDIT_MASTER.md`·`docs/code_reviews/`)의
> 줄 번호는 `3cb8f1c` 기준이라 #16(타입 힌트·docstring) 뒤로 밀렸다. 아래 위치는 현재 트리에서 다시 확인했다.

## 목적과 우선순위

이 문서는 [`AUDIT_MASTER.md`](AUDIT_MASTER.md)와 파일별 리뷰 [`docs/code_reviews/`](docs/code_reviews/README.md)에서 나온 항목 중
아직 남은 것을 한곳에 모은다. 항목마다 우선순위, 고칠 방향, 추적 이슈를 적는다. 감사 등급(High/Medium/Low)은 "얼마나 나쁜가"이고,
여기의 우선순위는 "무엇부터 하나"다.

| 우선순위 | 기준 |
|---|---|
| P1 | 틀린 숫자, 선행 정보(look-ahead), 데이터 무결성, 보안 |
| P2 | 견고성·운영 — 중단·동시 실행·오류 경로, 정책 위반 |
| P3 | 성능, 정리, 문서 |

모든 수정은 재발 방지 장치(시험, 린트 규칙, 변이 시험)를 함께 넣는다. 결과 숫자가 바뀌는 수정은 아래 "연구 정확성" 절을 따른다.

## 남은 작업

| ID | 제목 | 우선 | 영역 | 위치 (`ef9019c`) | 고칠 방향 | 이슈 | 상태 |
|---|---|---|---|---|---|---|---|
| M7 | SQLite 에서 오염 가드 우회 | P1 | storage | `src/swing_it/storage.py:582` | `check_price_end` 가 돌려준 날짜를 `YYYY-MM-DD` 로 바인딩 | [#19](https://github.com/younghwan91/swing-it/issues/19) | 닫힘 |
| — | src 의 `end` 없는 `read_prices` | P1 | news | `src/swing_it/news/pairs.py:450` | `end=hi_day`, 린트 (k) 가 `end=None` 도 위반으로 | [#19](https://github.com/younghwan91/swing-it/issues/19) | 닫힘 |
| M1 | `market_cap_asof[_bulk]` 원 종가·`knowledge_date` | P1 | storage | `src/swing_it/storage.py:987-1129` | `supply_demand.close` + `knowledge_date` as-of, 재검증 동반 | [#20](https://github.com/younghwan91/swing-it/issues/20) | 닫힘 |
| M8 | `recommend_holdings` 최신 주식수 | P1 | strategies | `src/swing_it/strategies/pead.py:292` | `asof` 이하 주식수로 as-of 조인 | [#20](https://github.com/younghwan91/swing-it/issues/20) | 닫힘 |
| M9 | hedge ADV 가 당일 포함 | P1 | strategies | `src/swing_it/strategies/hedge.py:75` | `shift(1)` 스위치 + 재검증 | [#21](https://github.com/younghwan91/swing-it/issues/21) | 닫힘 — A2 판정(정정 RV-2: T3 유지·T4 NO-GO), 핀 `==0.10.0` |
| M2 | `connect()` 읽기 전용 아님, 타임아웃 없음 | P1 | storage | `src/swing_it/storage.py:266-290` | 쓰기 두 곳 `readonly=False` 명시 → 기본 `readonly=True`, `connect_timeout` | [#22](https://github.com/younghwan91/swing-it/issues/22) | 닫힘 — 2026-12-07 daily_price_adjust 실행 성공(5,924,075행 upsert) |
| A5 | 린트 (d)(f)(g)(h) 위반 주입 시험 없음 | P2 | CI 린트 | `scripts/check_guardrails.py:136, 244` 외 | 규칙별 주입·거짓 양성 시험, (d)(g) 여러 줄·JOIN·`daily_bars_raw` | [#23](https://github.com/younghwan91/swing-it/issues/23) | 닫힘 |
| M5 | 변이 시험이 작업 트리를 제자리 수정 | P2 | scripts | `scripts/check_pipeline_mutations.py:60-71, 86` | 임시 사본에서 변이 | [#24](https://github.com/younghwan91/swing-it/issues/24) | 닫힘 |
| M6 | riskmodel 피클 캐시 비원자적 쓰기 | P2 | book | `src/swing_it/book/riskmodel.py:203-204` | 임시 파일 + `os.replace` | [#24](https://github.com/younghwan91/swing-it/issues/24) | 닫힘 |
| L6 | `record_stage` 동시 실행 레이스 | P2 | pipeline | `src/swing_it/pipeline/gate.py:752-846` | `fcntl.flock` | [#24](https://github.com/younghwan91/swing-it/issues/24) | 닫힘 |
| M3 | labelset 이 4xx 를 파싱 실패로 기록 | P2 | news | `src/swing_it/news/labelset.py:74-100, 201-202` | `raise_for_status`, `None` 행 재시도 | [#25](https://github.com/younghwan91/swing-it/issues/25) | 닫힘 |
| M4 | labelset 동기 호출·캐싱 없음 | P2 | news | `src/swing_it/news/labelset.py:177, 204, 310, 356` | `build_request`+`BatchJudge`, `system` 캐시 블록 | [#25](https://github.com/younghwan91/swing-it/issues/25) | 닫힘 |
| M10 | `avail_date` NULL 크래시 | P2 | features | `src/swing_it/features/fundamentals.py:136` | `astype("string")`+`errors="coerce"` | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L1 | SQLite `read_earnings` NULL 버전 누락 | P2 | storage | `src/swing_it/storage.py:505-511` | `COALESCE` 비교 | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L2 | `read_supply_demand` 기본 열 `individual` | P2 | storage | `src/swing_it/storage.py:641` | 기본 열에서 제외 | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L4 | `= ANY` Postgres 전용 | P2 | strategies | `src/swing_it/strategies/pead.py:367-369` | storage 헬퍼(SQLite 호환 `IN`) | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L5 | `sqlite3.connect` 미닫힘 | P2 | features | `src/swing_it/features/catalysts.py:74` | `contextlib.closing` | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L8 | 패널 캐시가 원본 반환 | P2 | engine | `src/swing_it/engine/panels.py:186-191` | `.copy()` 또는 쓰기 금지 | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| L9 | `bisect_left-1` 이 마지막 거래일로 감김 | P2 | news | `src/swing_it/news/pairs.py:580` | `i == 0` 이면 오류 | [#26](https://github.com/younghwan91/swing-it/issues/26) | 닫힘 |
| M11–M15, L15 | 핫패스 성능·메모리 | P3 | 여러 곳 | `features/fundamentals.py:45-69`, `price_adjust.py:732`, `storage.py:750,829,931` 외 | `AUDIT_MASTER.md` §2 표, `perf` 커밋은 결과 동일 확인 | [#27](https://github.com/younghwan91/swing-it/issues/27) | 닫힘 |
| L10 | `.gitignore` 보강 | P3 | 위생 | `.gitignore` | `.env.*`·`settings.local.json`·`graphify-out/`·`*.pkl` | [#28](https://github.com/younghwan91/swing-it/issues/28) | 닫힘 |
| L12 | `numpy`·`optuna` 미선언 | P3 | 의존성 | `pyproject.toml` | `numpy>=1.24`, extra `bo` | [#28](https://github.com/younghwan91/swing-it/issues/28) | 닫힘 |
| L7 | `KR_QUANT_DB` 접두 일치 | P3 | 설정 | `src/swing_it/storage.py:53` | #30 의 `swing_it.settings` 로 옮기며 정확히 일치 | — (#30 뒤) | 닫힘 — 이름이 정확히 같은 줄만 읽는다 |
| L11 | 형제 레포 `.env` 직접 파싱 | P2 | 보안 위생 | `src/swing_it/news/judge.py:1459-1470` | 환경 변수만 받고 없으면 멈춤, settings 로 | — (#30 뒤) | 닫힘 — 환경 변수만 읽는다 |
| L13 | `NAVER_SUPPLY_COLS` 참조 0 | P3 | 정리 | `src/swing_it/storage.py:648` | 문서용 상수로 유지하거나 docstring 으로(선택) | — | 선택 |
| L14 | 문서 드리프트 잔여 | P3 | 문서 | `docs/alpha-research.md` §5, `.gitignore:13` | §5 트리에 `book/`·`pipeline/`·`news/`, 린트 표에 (j)(k)(l), 주석의 스크립트 이름 | — (`.gitignore` 는 [#28](https://github.com/younghwan91/swing-it/issues/28)) | 닫힘 |

## 리뷰에서 나온 추가 Medium (이슈 미생성)

`docs/code_reviews/` 의 Medium 중 감사 요약표에 없는 것. 줄 번호는 `3cb8f1c` 기준이다. 연구 결과에 걸린 것은 아래 "연구 정확성" 절과
같은 경로로 다룬다.

| 출처 | 위치 | 내용 | 우선 |
|---|---|---|---|
| `validation/optimization.py.md` #1 | `validation/optimization.py:93-133` | BO 목적함수가 진입일로만 TRAIN 을 자른다 — OOS 에서 청산되는 거래가 TRAIN 에 들어간다 | P1(재검증) |
| `validation/walkforward.py.md` #1·#2 | `validation/walkforward.py:22, 31` | `walk_forward` 에 purge/embargo 배선이 없고 `fold_slices` 의 purge 는 opt-in | P1(재검증) |
| `price_adjust.py.md` P1·P2 | `price_adjust.py:574-592` | 조정가 판 식별자 없음(소급 변경 추적 불가), 원본에서 사라진 행을 지우지 않음 | P1 |
| `pipeline/gate.py.md` #1 | `pipeline/gate.py:295-300` | 증거 없는 fail 뒤에 같은 증거로 다시 pass 를 적을 수 있다 | P2 — 닫힘(2026-12-24) |
| `news/judge.py.md` #1~#3 | `news/judge.py:478-488, 649-662, 951-954` | 재개 시 judge 이름 불일치, GET 의 `TransportError` 무재시도, `adopt_batch` 가 요청 수만 확인 | P2 — 닫힘(2026-12-24) |
| `book/spec.py.md` #1, `book/accounting.py.md` #2 | `book/spec.py:34`, `book/accounting.py:81` | `DEFAULT_SPEC` 기본 인자가 재현 스위치를 조용히 끈 채 물려준다 | P2 |
| `features/catalysts.py.md` #1 | `features/catalysts.py:106-107` | 첫 거래일 앞 접수가 `days[0]` 에 몰린다 | P2 — 닫힘(2026-12-24, 기존 러너는 사건 창이 가격 시작보다 늦어 숫자 불변) |

## 연구 정확성 — 재검증으로만 다룬다

부록 A 의 A1~A4 와 M9 는 고치면 **게이트를 통과한 판정의 숫자가 바뀔 수 있다.** 그래서 조용한 코드 수정 PR 로 다루지 않는다.
[`docs/GUARDRAILS.md`](docs/GUARDRAILS.md)의 순서대로 사전등록(결과 전) → 실행 → 결과 커밋 → 검증 반영 정정 문단으로 간다.
기존 VERDICT 문단은 고치지 않는다. 추적은 [#21](https://github.com/younghwan91/swing-it/issues/21) 하나로 묶는다.

| ID | 위치 | 내용 | 재검증 방법 |
|---|---|---|---|
| A1 | krx-quant-core `backtest/crosssectional.py:213` | `staggered_tranche_backtest` 가 신호일 t 종가에 진입(당일 공시를 같은 종가에 산다) | core 에 `entry_lag`(기본 0 = 발표 수치 보존) → 지연 1 결과를 나란히 |
| A2 | krx-quant-core `backtest/crosssectional.py:90-91, 274-275` | 결성 시점 적격 조건이 청산일 종가 존재를 요구(보유 중 폐지 종목을 미리 뺀다) | `delisting_exit` 류 플래그 → 나란히 |
| A3 | `src/swing_it/strategies/pead.py:381-385`, `src/swing_it/features/fundamentals.py:303` | `avail_date` 단일 시간축 — 정기보고서 접수일 규칙 미적용 | `features/earnings_asof.yoy_strict_wide` 경로로 |
| A4 | `src/swing_it/strategies/pead.py:386-402` | `--staggered` 출력이 무비용인데 표시 없음 | 라벨은 바로 고친다(숫자 불변). 회전율 × 편도 비용 차감은 재검증 보고에 |
| M9 | `src/swing_it/strategies/hedge.py:75` | ADV 하한이 당일 거래대금 포함 | `trailing` 정의 스위치 → regime·hedge 나란히 |
| R1 | `src/swing_it/strategies/pead.py` `market_cap_panel`·`main` | `sw-pead` 가 주식수를 기준일로만 고르고 `knowledge_date` 를 안 본다 — 늦게 접수된 주식수가 먼저 쓰인다(M8 은 기준일 쪽만 닫았다). `storage.market_cap_asof*` 는 본다 | `read_shares_outstanding(knowledge_date=True)` + 같은 고르기 규칙을 스위치로 → 나란히 |
| R2 | `src/swing_it/features/fundamentals.py` `blend_rank` | 한쪽 순위가 없으면 그 몫이 0 으로 들어가 꼴찌보다 낮게 친다(가중치를 다시 나누지 않는다) | 가중치 재정규화 스위치 → 나란히 |
| R3 | `research/signals/contrarian_retail.py` `_sim_core` | numba 판은 급등주 10종목 미만인 날을, 파이썬 판 `simulate_momentum_long` 은 5종목 미만인 날을 건너뛴다 — 얇은 날의 트레이드가 numba 판에서 빠진다 | 문턱 하나로 → 나란히 |
| R4 | `src/swing_it/price_adjust.py` `_thin_before` | 거래정지(거래량 0)가 20행 넘게 이어지면 재개일의 감자·병합 점프가 `transfer_listing`(배수 1)으로 분류되고 진단에도 안 나온다. 2026-12-24 `daily_bars_adjusted` 에 정지 뒤 ±30% 밖 점프가 174건 남아 있다: 등락률과 맞는 진짜 움직임 13, 등락률이 없어 못 가른 것 161(대부분 정리매매로 보이는 하락), 가짜로 확인된 것 0 | 161건을 기업행동 공시와 대조 → 필요하면 거래량 0 인 날을 평균에서 빼고 표 재구축 |
| R5 | `src/swing_it/price_adjust.py` 심판 | 이음매 날의 가격 한 칸이 비거나 0 이면 앞뒤 전이를 못 재 이음매를 놓친다. ±30% 안의 미반영 기업행동(예: 20% 무상증자)은 등락률이 0 이어도 표시하지 않는다 | 진단 종류를 먼저 더해 건수를 센 뒤 결정 |

M1([#20](https://github.com/younghwan91/swing-it/issues/20))도 `research/experiments/inst_flow_accel_gate.py` 의 숫자를 바꿀 수 있어 같은 규칙으로 재실행을 사전등록한다.

두 재실행(#20 정정 IFA-2, #21 정정 RV-1)에서 위치 기반 리밸 격자가 패널 맨 앞의 ETF 전용 날짜 나흘에 밀린 것이 드러났다. 근본 수정·가드는 [#45](https://github.com/younghwan91/swing-it/issues/45).
A1·A2 의 코드 위치는 krx-quant-core 라 그 레포의 릴리스와 핀(`==0.7.0`) 갱신이 먼저다. 2026-12-08 `==0.10.0` 으로 올렸다.

## 아키텍처 확장

[`ARCHITECTURE.md`](ARCHITECTURE.md)의 경계를 바꾸지 않는 다음 단계다. 큰 재설계는 없다.

1. **원 종가 단일 원천.** 시총은 `supply_demand.close` × as-of 주식수 하나로 계산한다. 지금은 `sw-pead`(#13 에서 고침)와
   `market_cap_asof*`(M1)가 따로 구현한다. storage 에 정문 하나(`read_market_cap` 류)를 두고 두 곳이 그것을 부르게 한 뒤,
   린트 (g) 에 `daily_bars` 로 시총을 만드는 패턴을 더한다. 주식수 조회(L4)도 같은 헬퍼로 모은다.
2. **DB 세션 정책.** 기본 읽기 전용 + `connect_timeout`(M2). 쓰기는 `ARCHITECTURE.md` §6 의 세 경로만 `readonly=False` 로 연다.
   다음 단계로 `statement_timeout` 을 설정값으로 둔다(`scripts/compare_price_adjust.py` 가 이미 건다).
3. **설정 채택 (#30 뒤).** `swing_it.settings` 가 머지되면 `KR_QUANT_DB`(L7), `ANTHROPIC_API_KEY`(L11), `SWING_DART_DBS`,
   HTTP 타임아웃·재시도 상수(judge·labelset)를 그쪽에서 읽게 옮긴다. 운영 마운트가 import 하는 `storage`·`price_adjust`·`pipeline.checks`
   에 무거운 import 를 더하지 않는 제약은 그대로다.
4. **타입 검사 강화 (#18 뒤).** mypy 잡이 들어오면 처음엔 느슨하게 시작해 `pipeline/`·`storage.py`·`book/` 순으로 모듈별
   `disallow_untyped_defs` 를 켠다. #16 이 넣은 힌트가 기반이다. #30 의 TypedDict 스키마로 `dict` 반환값을 좁힌다.
5. **조정가 판 관리.** `daily_bars_adjusted` 에 판 식별자(커밋·실행 시각)나 실행 원장을 남기고, 사라진 행을 지운다
   (`price_adjust.py.md` P1·P2). quant-airflow 스키마 변경이라 그쪽에 요청한다.
6. **주문 실행.** [`docs/execution/DESIGN.md`](docs/execution/DESIGN.md)는 설계뿐이고 구현이 없다. 설계 결론대로 범위는
   종가 동시호가 바구니 실행기의 dry-run 까지이며, 실주문은 R 북 전진 판정 뒤 `require_execution_approval` 을 거쳐 켠다.
   린트 (l) 의 이름 기반 판정 강화(`check_guardrails.py.md` #5)가 그 전에 필요하다.

## 진행 중인 PR (이슈로 따로 만들지 않음)

없음(2026-12-07).

## 완료됨

| PR | 내용 |
|---|---|
| #12 | 정적 감사 `AUDIT_MASTER.md`(부록 A 포함), `ARCHITECTURE.md`, `AGENTS.md` |
| #13 | H1 `sw-pead` 시총 = 원 종가 × 그 시점 주식수, H2 `sw-pead --end` 기본값으로 오염 구간 제외, H3 judge 캐시 경로를 레포 기준으로 |
| #14 | 정적 경계값 단위 시험 8개 파일 |
| #15 | 파일별 코드 리뷰·데이터 흐름 명세 `docs/code_reviews/` |
| #16 | 타입 힌트·docstring, L3 `ADV_FLOOR` 단위 주석, L13 데드 심볼 3개(`_newey_west_t`·`PROMPT_VERSION`·`CAP_BAND`), L14 `__init__` docstring |
| #17 | README 정리, L14 `docs/guide.md` 의 "SELECT 전용" 서술과 구조 트리 |
| #18 | CI 권한·동시성·타임아웃, mypy 타입 검사 잡(무시 목록은 줄어들기만), pre-commit |
| #29 | 이 로드맵과 이슈 #19~#28 |
| #30 | 환경 변수용 `swing_it.settings` 와 HTTP 정책 상수, TypedDict 스키마 |
| #31 | L10 `.gitignore` 보강, L12 `numpy`·`optuna`(extra `bo`) 선언 (#28) |
| #32 | M2 Postgres 기본 읽기 전용·연결 타임아웃 (#22 — 2026-12-07 운영 DAG 성공 확인, 닫힘) |
| #33 | M7 정규화한 가격 끝 날짜 바인딩, 린트 (k) `end=None` 구멍 (#19) |
| #34 | M10·L1·L2·L5·L8·L9 경계값·SQLite/Postgres 동등성 (#26) |
| #35 | A5 린트 (d)(f)(g)(h) 위반 주입 시험, 여러 줄 SQL 탐지 (#23) |
| #36 | M5 변이 시험 임시 사본, M6 피클 캐시 원자적 쓰기, L6 원장 덧붙이기 잠금 (#24) |
| #37 | M3·M4 labelset HTTP 오류 중단, Batch·캐시 (#25) |
| #38 | M11~M15 핫패스 메모리·CPU, 동등성 시험 (#27) |
| #39 | PEAD·헤지 재검증 사전등록과 기본 꺼진 스위치 (#21) |
| #40 | M1·M8 원 종가 × 그 시점 주식수 시가총액 (#20) |
| #41 | PLW1514 인코딩 린트 |
| #42 | `inst_flow_accel` as-of 시총 재실행, 정정 IFA-2(C VOID, 판정 없음) (#20) |
| #43 | M11 as-of 결합 벡터화, L15, 핫패스 벤치(시간·피크 메모리 표) (#27) |
| #44 | PEAD·헤지 재검증 결과와 정정 RV-1(T1 유지·T2 지지 안 됨·T3 중간·T4 NO-GO) (#21) |
