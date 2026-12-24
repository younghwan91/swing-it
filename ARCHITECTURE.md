# ARCHITECTURE — swing-it

> 기준 커밋 `3cb8f1c`(main). 줄 번호는 이 커밋 기준이다. 연구 규율은 [`docs/GUARDRAILS.md`](docs/GUARDRAILS.md),
> 11단계 파이프라인 계약은 [`docs/PIPELINE.md`](docs/PIPELINE.md)가 정본이고, 이 문서는 코드가 실제로 어떻게 엮여 있는지를 적는다.

## 1. 경계 — 이 저장소가 하는 일과 하지 않는 일

| 맡는 것 | 맡지 않는 것(어디에 있나) |
|---|---|
| `kr_quant` DB(TimescaleDB) 또는 로컬 SQLite 를 **읽어** 알파 가설을 심사하는 라이브러리 `src/swing_it` | 데이터 수집·스키마·마이그레이션 → `quant-airflow` (`storage.py:1-11`, 스키마는 `quant-airflow/sql/init_timescale.sql`) |
| 실험 러너·판정문·시행 원장 `research/` | 섹터 수급 화면·일일 리포트 → `sector-flow` 저장소 |
| CI 가드레일 린트 `scripts/check_guardrails.py` | 스윙·미너비니·GA·모의매매 → 브랜치 `feature-combined-strategy`(`research/paper/`, `swing_it.live`, `swing_it.krx_session` 은 그 브랜치에만 있다) |
| 수정주가 재구축 `swing_it.price_adjust`(quant-airflow 가 `/opt/swing-it:ro` 로 마운트해 실행) | 주문 실행 → 설계만 있음(`docs/execution/DESIGN.md`) |

## 2. 디렉토리 구조

```
src/swing_it/            라이브러리. src 는 research 를 import 하지 않는다(린트 a)
  storage.py             DB 읽기 정문 + SQLite 대체 스키마 + 쓰기 2곳(아래 §6)
  price_adjust.py        daily_bars → daily_bars_adjusted 수정주가 재구축 (운영 마운트)
  core_layers.py         krx-quant-core 층(portfolio·risk·impact)의 지연 import(옛 핀 0.7.0 에는 없다)
  features/              유니버스·실적 as-of·수급·기술·변동성·DART 촉매 패널
  engine/                횡단면 백테스트 원시함수 (대부분 krx-quant-core 재노출) + recipe API
  strategies/            pead(유일 통과 알파, CLI sw-pead)·regime·lowvol·combo·hedge
  validation/            walk-forward 6폴드·purge/embargo, 견고 BO 목적함수, 민감도, IC, 생존편향 점검
  diagnostics/           R 분포·취약성·gate_report(PASS/FAIL 없는 리포터)·TRIALS/RUNS 원장·HAC
  book/                  월간 리밸런스 북: 순위 트랜치(R)·최적화(O), 비용·리스크·회계·널·패리티
  pipeline/              11단계 IntEnum, 해시 체인 PIPELINE.jsonl 게이트, 경계 모양 검사, CLI
  news/                  뉴스 LLM 판정(Message Batches, raw httpx)·쌍 구성·사전 거르개·판정 DB
research/
  TEMPLATE.md            실험 파이프라인 규약
  experiments/           러너 49개: *_gate.py, prop_gate.py(공용 심사 하버스), pead_optimizer_*, ml_forecast_*, smallcap_*
  signals/               신호 빌더·로더
  logs/<study>/          VERDICT.md·사전등록·검증 기록·결과 JSON·TRIALS.jsonl·PIPELINE.jsonl
  runs/<label>/RUNS.jsonl 게이트 실행 기록(simnode 에서만 쓴다)
scripts/                 check_guardrails.py(CI 린트), check_pipeline_mutations.py(가드 변이 시험),
                         compare_price_adjust.py, make_hero.py·hero_style.py·make_research_figures.py(그림)
tests/                   평면 test_*.py 70여 개 + golden/(골든·생성기) + real_db/(옵트인) + book_fixtures.py·solver_replay.py
                         + pipeline_mutations{,_core}.toml
examples/                합성 데이터 데모 2개 (DB 불요)
docs/                    guide·PIPELINE·GUARDRAILS·alpha-research·전략 문서·images/
deploy/crontab.simnode   평일 07:43 모의매매 크론 (fcs 워크트리 스크립트를 실행)
.github/workflows/       ci.yml, commit-identity.yml
.pre-commit-config.yaml  로컬 커밋 전 검사(ruff·YAML·TOML·비밀키·큰 파일·가드레일 린트). CI `pre-commit` 잡과 같다
```

## 3. 데이터 흐름

```
 quant-airflow 수집 ──► TimescaleDB kr_quant ─┐            (없으면 data/swing_it.db SQLite, storage.SCHEMA)
                                               ▼
 [1·2단계 읽기]   storage.connect(dsn)  →  read_prices(end=…)   read_earnings(asof=…)   read_supply_demand …
                  │   end ≥ 2026-09-14 이면 pipeline.checks.check_price_end 가 CheckError
                  │   상장폐지 종목이 빠졌으면 _assert_universe_has_delisted 가 실패
                  ▼
 [1단계 유니버스] features.universe.rank_band_eligible / u_exclusion_causes   (거래대금 기준, 시점 고정)
                  ▼
 [3단계 신호]     features.earnings_asof.yoy_strict_wide · features.fundamentals.combined_signal
                  · research/signals/*   →  pipeline.checks.check_signal
                  ▼
 [4단계 IC]       validation.ic.daily_rank_ic · quintile_excess · ic_permutation_null · fold_ic
                  ▼
 [시뮬레이션]  ┌ 트레이드 표본 경로: engine.recipe.run_recipe / sim_crosssectional.rank_tilt_backtest
              │                      → (returns, entry_dates)
              └ 북 경로(6~9단계):  book.riskmodel.load_guarded → seam.seam_guard → build_panels → build_models(피클 캐시)
                                  → book.rank.r_target | book.optimized.o_target → book.costs.trade_costs
                                  → book.accounting.simulate + check_invariants → book.metrics.book_summary
                                  → book.nulls.permutation_nulls · diagnostics.hac.ols_hac
                  ▼
 [심사 배터리]    research/experiments/prop_gate.py: walk_forward(FOLDS) · 비용 1·2배 · 미접촉 구간
                  · r_distribution.dist_shape · fragility_report · gate_report · random_entry_control(널)
                  ├─► diagnostics.trials.record_trial    → research/logs/<label>/TRIALS.jsonl   (덧붙이기)
                  └─► diagnostics.runs.record_gate_run   → research/runs/<label>/RUNS.jsonl     (simnode 만)
                  ▼
 [파이프라인 게이트] require_stage(study, Stage.X) 를 데이터 읽기 전에 호출
                  python -m swing_it.pipeline record … → research/logs/<study>/PIPELINE.jsonl (해시 체인)
                  ▼
 [출력]           사람이 쓰는 research/logs/<study>/VERDICT.md · 결과 JSON · docs/images/*.png
```

곁가지 두 개:

- **수정주가 재구축(쓰기).** `python -m swing_it.price_adjust --rebuild-db` → `rebuild_adjusted_table`(`price_adjust.py:574`)
  → `storage.upsert_daily_bars_adjusted`(`storage.py:365`). quant-airflow `weekly_price_adjust` DAG 가 운영 체크아웃을 마운트해 부른다.
  그래서 `~/git/swing-it` main 의 이 두 파일은 사실상 운영 코드다.
- **뉴스 판정.** `news.pairs.build_pairs`(기사×종목 쌍) → `news.prefilter.keep_pair` → `news.prompt.build_prompt`
  → `news.judge.BatchJudge`(Message Batches 제출·폴링·결과) → `news.judgments_db.write_judgments`(quant-airflow DB 의 `article_judgments`).

## 4. 모듈 의존 그래프 (src 내부)

```
storage ──(지연)──► pipeline.checks ──► price_adjust (AFTERMARKET_FROM)
price_adjust ──(지연)──► storage
pipeline.gate ──► pipeline.stages            pipeline.__main__ ──► gate, stages
features.earnings_asof ──► features.fundamentals, storage
engine.recipe ──► engine.panels, engine.sim_crosssectional
strategies.pead ──► engine.{metrics,panels,sim_crosssectional}, features.fundamentals, storage
strategies.lowvol ──► engine.*, features.volatility          strategies.combo ──► engine.metrics
validation.ic ──► engine.metrics, engine.panels, features.universe, validation.keys
validation.sensitivity ──► validation.optimization, validation.walkforward
diagnostics.gate_report ──► diagnostics.fragility           diagnostics.runs ──► diagnostics.trials
book.accounting ──► book.{context,costs,optimized,rank,risk,spec}, features.universe
book.context ──► book.costs, engine.panels
book.{costs,optimized,riskmodel} ──► core_layers           book.riskmodel ──► book.{pool,seam}, storage.read_seam_sources
book.nulls ──► book.{accounting,context,metrics,pool,spec}, validation.keys
book.{parity,rank,spec} ──► features.universe
news.judge ──► news.{judgments_db,prefilter,prompt}        news.judgments_db ──► news.{prompt,sweep}, storage
news.pairs ──► news.{prefilter,sweep}, storage             news.import_legacy ──► news.{judge,judgments_db,pairs,prompt}
news.labelset ──► news.prompt
```

`storage`↔`price_adjust`↔`pipeline.checks` 순환은 함수 안 지연 import 로 끊는다. 가격 조정 마운트가 pipeline 패키지를 끌어오지 않게 하려는 것이다(`storage.py:491` 주석).

**외부 패키지**

| 층 | 외부 의존 |
|---|---|
| storage | sqlite3, psycopg2(지연, `pg` extra), pandas, numpy |
| price_adjust · features · strategies · pipeline.checks | numpy, pandas (pipeline.gate·stages 는 표준 라이브러리만 — 린트가 읽는다) |
| engine | krx-quant-core `backtest.panels`·`backtest.crosssectional`·`stats.metrics` |
| validation | krx-quant-core `stats.cv`, scipy, optuna(지연, `bo` extra) |
| diagnostics | krx-quant-core `stats.{fragility,sharpe,trials}`·`runtime` |
| book | scipy, krx-quant-core `market`·`costs`, `core_layer` 경유 `portfolio.optimize`·`risk.factor_model`·`data.risk_inputs`(core main 커밋 전용) |
| news | httpx, psycopg2, krx-quant-core `market.session` |

**research → src** 사용 빈도(import 수): `storage` 48, `features.fundamentals` 21, `pipeline` 17, `validation.optimization` 11,
`engine.panels`·`diagnostics.trials`·`book.nulls` 9. 러너는 krx-quant-core(`risk.factor_model`, `backtest.crosssectional`, `data.*`)도 직접 쓴다.

## 5. 진입점

| 진입점 | 하는 일 |
|---|---|
| `sw-pead` (`strategies/pead.py:main`) | 게이트 통과 알파 PEAD 재현 백테스트. `--earnings-csv` 필수 |
| `python -m swing_it.pipeline {status\|record\|verify} [study]` | 연구별 11단계 진행 상태 조회·기록·원장 검증 |
| `python -m swing_it.price_adjust [--rebuild-db]` | 수정주가 진단 / 표 재구축(쓰기) |
| `python -m swing_it.news.judge [--dry-run] [--budget-usd N]` | 뉴스 배치 판정 |
| `python -m swing_it.news.labelset {sample\|teacher\|eval}` | 교사 라벨·프롬프트 평가(Batch API, `--sync` 면 동기 호출) |
| `python -m swing_it.news.pairs`, `…news.import_legacy` | 쌍 구성 / 1회성 이관 |
| `research/experiments/prop_gate.py` | 심사 배터리 + 랜덤 음성대조 데모(DB 불요) |
| `scripts/check_guardrails.py` | CI 가드레일 린트(표준 라이브러리만) |
| `scripts/check_pipeline_mutations.py [--spec …]` | 가드를 하나씩 지웠을 때 지정 시험이 정말 빨개지는지 확인 |

**CI** (`.github/workflows/ci.yml`) — 권한은 `contents: read`, 같은 PR 의 이전 실행은 취소(`concurrency`), 잡마다 `timeout-minutes`. 필수 상태 검사 이름(`pipeline-mutations`·`test (3.x)`·`research`·`check-identity`)과 ruff 핀·훅 범위의 일치는 `tests/test_ci_config.py` 가 지킨다.

| 잡 | 파이썬 | 내용 |
|---|---|---|
| `pipeline-mutations` | 3.12 | `.[dev]` 설치 → `check_pipeline_mutations.py` (`tests/pipeline_mutations.toml`) |
| `test` | 3.11·3.12·3.13 | `ruff check src/ tests/ research/ scripts/ examples/` → `check_guardrails.py` → `pytest -q` |
| `research` | 3.12 | `.[dev,ml,bo,portfolio]` → ML·PEAD 최적화·북·numba/optuna 시험, **건너뛰면 실패** → 코어 변이 3개 |
| `locked` | 3.13 | `uv sync --locked --extra dev` → `pytest -q` (문서의 `uv run` 환경, `uv.lock` 어긋남 검사) |
| `typecheck` | 3.12 | `.[dev]` + `mypy==2.4.1` → `mypy` (설정은 pyproject `[tool.mypy]`, 면제 목록은 줄어들기만 한다) |
| `pre-commit` | 3.12 | `pre-commit==4.2.0` → `pre-commit run --all-files` (`.pre-commit-config.yaml`, 원장 비교 때문에 `fetch-depth: 0`) |
| `commit-identity` | — | 작성자·커미터 이메일 허용 목록 |

## 6. 외부 인터페이스 명세

### 환경 변수

| 변수 | 읽는 곳 | 용도 | 기본값 |
|---|---|---|---|
| `KR_QUANT_DB` | `storage.py:38,47,60`, `news/judgments_db.py:283`, `scripts/compare_price_adjust.py:39`, 러너 다수 | Postgres DSN | 비면 SQLite `data/swing_it.db`. `.env` 는 `load_env_db()` 를 부를 때만 읽는다 |
| `ANTHROPIC_API_KEY` | `news/judge.py:995`, `news/labelset.py:59` | Anthropic `x-api-key` | 없으면 멈춘다. 다른 레포의 `.env` 는 읽지 않는다 |
| `SWING_DART_DBS` | `features/catalysts.py:44` | DART SQLite 경로들(`os.pathsep` 구분) | `~/git/scalp-it/data/*.db` |
| `OMP_NUM_THREADS` | `book/pool.py:13` | 포크 풀 전에 미설정이면 경고 | — |
| `PIPELINE_BASE_REF` | `scripts/check_guardrails.py:844` | 원장 덧붙이기 검사 기준 | `origin/main` + `origin/develop` 와 갈라진 지점 |
| `CI` | `scripts/check_guardrails.py:855` | 기준 ref 가 없을 때 CI 에서는 오류로 | — |
| `SWING_IT_B_CACHE` 외 | `tests/real_db/test_b_json_reproduction.py` | 실 DB 재현 시험(옵트인) | 없으면 건너뜀 |

`.env.example` 은 `KR_QUANT_DB` 하나만 적는다.

`src` 안에서 위 표의 `KR_QUANT_DB`·`ANTHROPIC_API_KEY`·`SWING_DART_DBS`·`OMP_NUM_THREADS` 는 `swing_it.settings` 의
`load_settings()` 로 호출 시점에 읽는다(변수 이름 상수, 뉴스 클라이언트의 HTTP 타임아웃·재시도 정책도 거기 있다).
설계와 새 설정을 더하는 법은 [docs/design/typed-config.md](docs/design/typed-config.md)에 있다.

### 데이터베이스 테이블

| 테이블 | 읽는 함수 | 비고 |
|---|---|---|
| `daily_bars_adjusted` | `storage.read_prices` | 수정주가. `volume` 은 조정 안 됨 → ADV 는 `trade_value`(백만원) |
| `daily_bars` | `price_adjust.read_inputs`, `shares_backfill_pending` | **원 일봉이 아니다** — 내려받은 덩어리마다 기준이 다른 키움 수정주가(`price_adjust.py:5-9`). 2026-09-14~ 고가·저가·종가·거래량 애프터마켓 오염 |
| `daily_bars_raw`, `corporate_actions` | `read_seam_sources`, `price_adjust.read_inputs` | 원주가(마지막 날은 19:00 스냅숏) · 이음매 검사. 원 종가는 `supply_demand.close` 가 먼저다 |
| `earnings` | `read_earnings` | `knowledge_date` 버전. `avail_date` 는 마감일 고정값(미래정보 함정) |
| `earnings_disclosures` | `read_periodic_filings` | `kind='periodic'` 접수일 |
| `supply_demand` | `read_supply_demand`, `price_adjust`, `read_seam_sources`, `market_cap_asof[_bulk]` | 주체 열은 순매매 **수량**. NULL ≠ 0. `close` 는 원 종가(부호 붙음 → 절댓값) |
| `naver_investor_trend`, `naver_research_reports` | `read_investor_trend`, `read_research_reports` | |
| `shares_outstanding_history`, `backfill_markers` | `read_shares_outstanding`, `market_cap_asof*`, `price_adjust.read_shares` | `knowledge_date` as-of |
| `delisted_stocks`, `stocks` | `_assert_*_has_delisted`, `news/pairs.load_stocks` | `stocks` 는 현재 스냅샷 |
| `news_articles`, `news_company_feed*` | `news/pairs.py`, `judgments_db.key_map` | |
| `judges`, `article_judgments` | `news/judgments_db.py` | **쓰기** 대상 |

**쓰기 경로**는 세 곳이다.
- `daily_bars_adjusted` upsert: `storage.upsert_daily_bars_adjusted` ← `price_adjust.rebuild_adjusted_table`.
- `judges`·`article_judgments` INSERT: `news/judgments_db.py:147,160`.
- SQLite 로컬 스키마 생성: `storage.init_db`.

`storage.connect()` 는 Postgres 세션을 기본 읽기 전용(`set_session(readonly=True)`)으로 열고 `connect_timeout=settings.PG_CONNECT_TIMEOUT_S`(10초)를 건다. 위 두 Postgres 쓰기 경로만 `readonly=False` 를 명시한다(`price_adjust.main` 의 `--rebuild-db`, `judgments_db.connect_db`). 새 쓰기 경로는 `tests/test_storage.py::test_only_known_writers_open_a_writable_session` 의 목록에 올려야 통과한다.

### 외부 HTTP

| 호출자 | 엔드포인트 | 타임아웃·재시도 |
|---|---|---|
| `news/judge.py` `_http`(`:479`) | `api.anthropic.com/v1/messages/batches`(조회·결과), `/v1/messages/count_tokens` | 120초. 429·5xx·전송 오류에 최대 6회, 5초부터 두 배씩, 상한 300초 |
| `news/judge.py` `submit`(`:503`) | POST `/v1/messages/batches` | 5xx·전송 오류는 **재시도하지 않고** `SubmitUncertain` 으로 상태에 기록(중복 과금 방지). 429 만 `retry-after` 를 존중해 재시도 |
| `news/labelset.py` `_post`(`:66`) | POST `/v1/messages`(동기) | 180초. 4회, 5·10·15초 대기 |

모델은 `claude-haiku-5-5` 고정(`news/prompt.py:232`). 시스템 지시문에 `cache_control: ephemeral`. 배치당 요청 10,000개로 자른다.

### 로컬 파일

| 경로 | 읽기/쓰기 | 주체 |
|---|---|---|
| `research/logs/<label>/TRIALS.jsonl` | 덧붙이기 | `diagnostics.trials.record_trial` |
| `research/runs/<label>/RUNS.jsonl` | 덧붙이기(simnode 만) | `diagnostics.runs.record_gate_run` |
| `research/logs/<study>/PIPELINE.jsonl` | 덧붙이기(해시 체인) | `pipeline.gate.record_stage` |
| `data/swing_it.db` | 읽기·쓰기 | SQLite 대체 DB (gitignore) |
| `data/eval/judge_runs/<judge>/…` | 읽기·쓰기 | `news/judge.py` 작업 상태(정본은 DB) |
| risk-model 피클 `<path>_in<hash>` | 읽기·쓰기 | `book/riskmodel.build_models` |
| `docs/images/*.png` | 쓰기 | 그림 스크립트 |
| `~/git/scalp-it/data/*.db`, `~/git/daytrade-it/data/…` | 읽기 | `features/catalysts.py`, `news/labelset.py` (형제 레포 결합) |

## 7. 불변식과 그것을 지키는 장치

| 불변식 | 지키는 장치 |
|---|---|
| src 는 research 를 import 하지 않는다 | 린트 (a) |
| 가격·실적은 정문으로만 읽는다 | 린트 (d)(g), `test_read_prices_guard.py` |
| 2026-09-14 이후 오염 가격을 읽지 않는다 | `check_price_end` + 린트 (k) 의 `end=` 검사 |
| 생존편향 조인 금지 | 린트 (g2), `_assert_universe_has_delisted` |
| 게이트는 공용 하버스·시행 기록·판정문을 갖는다 | 린트 (b)(e)(f)(h) |
| 판정 문자열을 코드에 박지 않는다 | 린트 (c) |
| 파이프라인 단계 순서·원장 덧붙이기 | 린트 (k) + `pipeline.gate` 해시 체인 + 변이 시험 |
| 주문 경로는 승인 게이트를 거친다 | 린트 (l) |
| 원장은 손으로 고치지 않는다 | `.claude/settings.json` 의 `Edit` deny(TRIALS·RUNS·paper). `PIPELINE.jsonl` 은 린트 (k) 가 지킨다 |
| 가드를 지우면 시험이 빨개진다 | `check_pipeline_mutations.py` + `test_check_guardrails.py`(규칙마다 위반 주입) |
