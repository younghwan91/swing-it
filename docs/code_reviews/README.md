# 코드 리뷰·데이터 흐름 명세 — 파일별

> 기준 커밋 `3cb8f1c`(main). 줄 번호는 이 커밋 기준이다. 감사 요약과 등급별 패치 로드맵은 [`AUDIT_MASTER.md`](../../AUDIT_MASTER.md),
> 모듈 사이의 흐름은 [`ARCHITECTURE.md`](../../ARCHITECTURE.md)에 있다. 이 폴더는 그 둘의 근거가 되는 **파일 하나당 문서 하나**다.

경로 규칙: 소스 `src/swing_it/book/costs.py` 의 문서는 `docs/code_reviews/src/swing_it/book/costs.py.md` 다.
대상은 `src/swing_it/` 의 65개 파일 전부와 CI 도구 스크립트 3개(`check_guardrails.py`, `check_pipeline_mutations.py`,
`compare_price_adjust.py`)다. 그림 스크립트와 `examples/` 는 대상이 아니다.

문서마다 같은 7절 구조다: 1 역할 · 2 공개 API 표 · 3 데이터 흐름(입력 → 처리 → 출력, 흐름도) · 4 의존 관계(호출자 grep 결과) ·
5 함수별 심층 리뷰 · 6 발견 사항 표 · 7 테스트 커버리지.

## 심각도 합계

Critical 0 · High 10 · Medium 45 · Low 64 · Info 132. 발견 사항 표 행을 기계적으로 센 근사치다.

## High 발견 (전부 "확인 필요" 표시가 붙었거나 판정 숫자를 바꾼다 — AUDIT_MASTER 부록 A 로 보냄)

| 문서 | 위치 | 내용 |
|---|---|---|
| [pead.py](src/swing_it/strategies/pead.py.md) #1 · [sim_crosssectional.py](src/swing_it/engine/sim_crosssectional.py.md) #2 | core `backtest/crosssectional.py:213` | `staggered_tranche_backtest` 는 신호일 t 종가에 진입한다. PEAD 신호는 `avail_date ≤ t` 라 당일 공시를 같은 날 종가에 산다. `rank_tilt_backtest` 는 t+1 진입이라 두 경로의 규약이 다르다 |
| [pead.py](src/swing_it/strategies/pead.py.md) #2 · [sim_crosssectional.py](src/swing_it/engine/sim_crosssectional.py.md) #1 | core `backtest/crosssectional.py:90-91, 274-275` | 결성 시점 적격 조건이 청산일 종가의 존재를 요구한다. 보유 중 폐지·정지 종목을 미리 빼는 미래 정보 조건이다 |
| [pead.py](src/swing_it/strategies/pead.py.md) #3 · [fundamentals.py](src/swing_it/features/fundamentals.py.md) #1 | `strategies/pead.py:294-316`, `features/fundamentals.py:290-292` | `sw-pead`·`combined_signal` 이 `avail_date` 단일 시간축을 쓴다. 정기보고서 접수일 규칙(`features/earnings_asof.py`)을 따르지 않는다 |
| [pead.py](src/swing_it/strategies/pead.py.md) #4 | `strategies/pead.py:318-334` | `sw-pead --staggered` 는 비용을 떼지 않는데 출력에 표시가 없다 |
| [pead.py](src/swing_it/strategies/pead.py.md) #7 | `strategies/pead.py:305` | `end=` 없는 가격 읽기 — AUDIT_MASTER H2, PR `fix/audit-critical-high` 에서 고침 |
| [storage.py](src/swing_it/storage.py.md) S1 | `storage.py:807-833, 883-918` | `market_cap_asof[_bulk]` 가 키움 수정주가 종가를 쓰고 주식수 `knowledge_date` 를 무시 — AUDIT_MASTER M1 |
| [check_guardrails.py](scripts/check_guardrails.py.md) #1 | `scripts/check_guardrails.py:143, 225, 272, 975` | 규칙 (d)(f)(g)(h)에 위반 주입 시험이 없다(GUARDRAILS §4.5) |

## 파일별 발견 수

| 문서 | Critical | High | Medium | Low | Info |
|---|---|---|---|---|---|
| [`scripts/check_guardrails.py`](scripts/check_guardrails.py.md) | 0 | 1 | 4 | 5 | 5 |
| [`scripts/check_pipeline_mutations.py`](scripts/check_pipeline_mutations.py.md) | 0 | 0 | 1 | 1 | 4 |
| [`scripts/compare_price_adjust.py`](scripts/compare_price_adjust.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/book/accounting.py`](src/swing_it/book/accounting.py.md) | 0 | 0 | 2 | 2 | 2 |
| [`src/swing_it/book/context.py`](src/swing_it/book/context.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/book/costs.py`](src/swing_it/book/costs.py.md) | 0 | 0 | 0 | 1 | 3 |
| [`src/swing_it/book/__init__.py`](src/swing_it/book/__init__.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/book/metrics.py`](src/swing_it/book/metrics.py.md) | 0 | 0 | 0 | 1 | 3 |
| [`src/swing_it/book/nulls.py`](src/swing_it/book/nulls.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/book/optimized.py`](src/swing_it/book/optimized.py.md) | 0 | 0 | 1 | 1 | 2 |
| [`src/swing_it/book/parity.py`](src/swing_it/book/parity.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/book/pool.py`](src/swing_it/book/pool.py.md) | 0 | 0 | 0 | 1 | 0 |
| [`src/swing_it/book/rank.py`](src/swing_it/book/rank.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/book/riskmodel.py`](src/swing_it/book/riskmodel.py.md) | 0 | 0 | 0 | 1 | 1 |
| [`src/swing_it/book/risk.py`](src/swing_it/book/risk.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/book/seam.py`](src/swing_it/book/seam.py.md) | 0 | 0 | 0 | 1 | 1 |
| [`src/swing_it/book/spec.py`](src/swing_it/book/spec.py.md) | 0 | 0 | 1 | 1 | 1 |
| [`src/swing_it/core_layers.py`](src/swing_it/core_layers.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/diagnostics/fragility.py`](src/swing_it/diagnostics/fragility.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/diagnostics/gate_report.py`](src/swing_it/diagnostics/gate_report.py.md) | 0 | 0 | 0 | 0 | 3 |
| [`src/swing_it/diagnostics/hac.py`](src/swing_it/diagnostics/hac.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/diagnostics/__init__.py`](src/swing_it/diagnostics/__init__.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/diagnostics/r_distribution.py`](src/swing_it/diagnostics/r_distribution.py.md) | 0 | 0 | 0 | 1 | 3 |
| [`src/swing_it/diagnostics/runs.py`](src/swing_it/diagnostics/runs.py.md) | 0 | 0 | 1 | 1 | 2 |
| [`src/swing_it/diagnostics/trials.py`](src/swing_it/diagnostics/trials.py.md) | 0 | 0 | 1 | 2 | 1 |
| [`src/swing_it/engine/__init__.py`](src/swing_it/engine/__init__.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/engine/metrics.py`](src/swing_it/engine/metrics.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/engine/panels.py`](src/swing_it/engine/panels.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/engine/recipe.py`](src/swing_it/engine/recipe.py.md) | 0 | 0 | 0 | 1 | 1 |
| [`src/swing_it/engine/sim_crosssectional.py`](src/swing_it/engine/sim_crosssectional.py.md) | 0 | 2 | 3 | 2 | 1 |
| [`src/swing_it/features/catalysts.py`](src/swing_it/features/catalysts.py.md) | 0 | 0 | 1 | 1 | 1 |
| [`src/swing_it/features/earnings_asof.py`](src/swing_it/features/earnings_asof.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/features/flows.py`](src/swing_it/features/flows.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/features/fundamentals.py`](src/swing_it/features/fundamentals.py.md) | 0 | 1 | 2 | 1 | 2 |
| [`src/swing_it/features/__init__.py`](src/swing_it/features/__init__.py.md) | 0 | 0 | 0 | 0 | 0 |
| [`src/swing_it/features/technical.py`](src/swing_it/features/technical.py.md) | 0 | 0 | 0 | 1 | 1 |
| [`src/swing_it/features/universe.py`](src/swing_it/features/universe.py.md) | 0 | 0 | 1 | 1 | 2 |
| [`src/swing_it/features/volatility.py`](src/swing_it/features/volatility.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/__init__.py`](src/swing_it/__init__.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/news/import_legacy.py`](src/swing_it/news/import_legacy.py.md) | 0 | 0 | 0 | 1 | 3 |
| [`src/swing_it/news/__init__.py`](src/swing_it/news/__init__.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/news/judge.py`](src/swing_it/news/judge.py.md) | 0 | 0 | 3 | 4 | 6 |
| [`src/swing_it/news/judgments_db.py`](src/swing_it/news/judgments_db.py.md) | 0 | 0 | 0 | 1 | 3 |
| [`src/swing_it/news/labelset.py`](src/swing_it/news/labelset.py.md) | 0 | 0 | 4 | 2 | 2 |
| [`src/swing_it/news/pairs.py`](src/swing_it/news/pairs.py.md) | 0 | 0 | 1 | 2 | 3 |
| [`src/swing_it/news/prefilter.py`](src/swing_it/news/prefilter.py.md) | 0 | 0 | 0 | 0 | 3 |
| [`src/swing_it/news/prompt.py`](src/swing_it/news/prompt.py.md) | 0 | 0 | 0 | 0 | 5 |
| [`src/swing_it/news/sweep.py`](src/swing_it/news/sweep.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/pipeline/checks.py`](src/swing_it/pipeline/checks.py.md) | 0 | 0 | 0 | 0 | 4 |
| [`src/swing_it/pipeline/gate.py`](src/swing_it/pipeline/gate.py.md) | 0 | 0 | 1 | 2 | 4 |
| [`src/swing_it/pipeline/__init__.py`](src/swing_it/pipeline/__init__.py.md) | 0 | 0 | 0 | 0 | 0 |
| [`src/swing_it/pipeline/__main__.py`](src/swing_it/pipeline/__main__.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/pipeline/stages.py`](src/swing_it/pipeline/stages.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/price_adjust.py`](src/swing_it/price_adjust.py.md) | 0 | 0 | 3 | 3 | 2 |
| [`src/swing_it/storage.py`](src/swing_it/storage.py.md) | 0 | 1 | 3 | 6 | 1 |
| [`src/swing_it/strategies/combo.py`](src/swing_it/strategies/combo.py.md) | 0 | 0 | 1 | 1 | 1 |
| [`src/swing_it/strategies/hedge.py`](src/swing_it/strategies/hedge.py.md) | 0 | 0 | 3 | 1 | 1 |
| [`src/swing_it/strategies/__init__.py`](src/swing_it/strategies/__init__.py.md) | 0 | 0 | 0 | 0 | 1 |
| [`src/swing_it/strategies/lowvol.py`](src/swing_it/strategies/lowvol.py.md) | 0 | 0 | 1 | 2 | 1 |
| [`src/swing_it/strategies/pead.py`](src/swing_it/strategies/pead.py.md) | 0 | 5 | 3 | 2 | 2 |
| [`src/swing_it/strategies/regime.py`](src/swing_it/strategies/regime.py.md) | 0 | 0 | 0 | 1 | 2 |
| [`src/swing_it/validation/ic.py`](src/swing_it/validation/ic.py.md) | 0 | 0 | 1 | 1 | 2 |
| [`src/swing_it/validation/__init__.py`](src/swing_it/validation/__init__.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/validation/keys.py`](src/swing_it/validation/keys.py.md) | 0 | 0 | 0 | 0 | 0 |
| [`src/swing_it/validation/optimization.py`](src/swing_it/validation/optimization.py.md) | 0 | 0 | 1 | 1 | 2 |
| [`src/swing_it/validation/sensitivity.py`](src/swing_it/validation/sensitivity.py.md) | 0 | 0 | 0 | 1 | 1 |
| [`src/swing_it/validation/universe_hygiene.py`](src/swing_it/validation/universe_hygiene.py.md) | 0 | 0 | 0 | 0 | 2 |
| [`src/swing_it/validation/walkforward.py`](src/swing_it/validation/walkforward.py.md) | 0 | 0 | 2 | 0 | 3 |
