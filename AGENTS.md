# swing-it — 코딩 에이전트 작업 지침

> `AGENTS.md` 가 정본이고 `CLAUDE.md` 는 이 파일을 불러오는 한 줄(`@AGENTS.md`)이다. 규칙은 여기에만 적는다.

한국 주식(KOSPI·KOSDAQ) 리서치 레포. main = 알파 심사 프레임워크(공개, MIT). 섹터 수급 관측 화면·일일 리포트는 2026-11 별도 저장소로 옮겼다(`~/git/sector-flow`).
사용자의 실제 연구(스윙·미너비니·진화 GA·모의매매)는 대부분 **`feature-combined-strategy`**(이하 **fcs**, 작업용 워크트리
`~/orca/workspaces/swing-it/feature-combined-strategy`)에 있고 main 에 머지되지 않았다. 아래에서 "(fcs)" 표시 경로는 main 에 없다.
**07:43 모의매매 크론은 그 워크트리가 아니라 Orca 밖 clone `~/srv/swing-it-paper`(fcs 단일 브랜치)에서 돈다** — Orca 사이드바 정리가 워크트리를 세 번 지웠다(2026-12-21 이전).
장부는 cron 이 origin/fcs 로 push 하니 워크트리에선 `git pull` 로 받는다. `~/srv/swing-it-paper` 에서는 손으로 편집·커밋하지 않는다(장부 밖 커밋이 섞이면 push 가 보류된다).

## 아키텍처 요약 (자세히는 `ARCHITECTURE.md`)
- `src/swing_it` = 읽기 측 라이브러리. 흐름: `storage.read_*`(정문) → `features/`(유니버스·as-of 신호) → `engine/`·`book/`(시뮬레이션)
  → `validation/`·`diagnostics/`(walk-forward·널·R 분포·gate_report) → `research/experiments/prop_gate.py` 심사 배터리
  → 원장(`TRIALS.jsonl`·`RUNS.jsonl`·`PIPELINE.jsonl`) → 사람이 쓰는 `research/logs/<study>/VERDICT.md`.
- `pipeline/` = 11단계 게이트. 데이터를 읽는 러너는 `PIPELINE = ("<study>", Stage.X)` 를 선언하고 읽기 전에 `require_stage` 를 부른다(린트 k).
- 쓰기는 세 곳뿐이다: `price_adjust.rebuild_adjusted_table`(→ `daily_bars_adjusted`, quant-airflow 가 운영 마운트로 실행),
  `news/judgments_db`(→ `judges`·`article_judgments`), SQLite `init_db`. 그 밖의 코드는 DB 에 쓰지 않는다.
- `storage.py`·`price_adjust.py`·`pipeline/checks.py` 는 운영 마운트가 import 한다. 이 셋에 무거운 import 를 모듈 최상단에 더하지 않는다
  (`storage.read_prices` 등이 pandas 를 함수 안에서 import 하는 이유다).
- krx-quant-core 는 `==0.10.1` 핀(2026-12-21, 0.10.0 에서 올림 — kiwoom-client 상한만 `<0.8` 로 넓힌 릴리스라 코드는 0.10.0 과 같다). portfolio·risk·impact 층은 0.10.0 부터 있지만 옛 환경에서 죽지 않도록 `core_layers.core_layer()` 로만 지연 로드한다.

## 코드 컨벤션·금지 패턴
- 파일마다 `from __future__ import annotations`. 주석·docstring 은 한국어가 기본. 선택 의존(psycopg2·optuna·numba·cvxpy)은 함수 안에서
  `# noqa: PLC0415` 를 달아 import 하고, 시험은 `pytest.importorskip` 로 건너뛴다(단 CI `research` 잡은 건너뛰면 실패).
- ruff 규칙은 `E4,E7,E9,F,PLW1514` 로 고정(PLW1514 = 파일 열 때 `encoding="utf-8"` 필수 — Windows 한글 깨짐 방지)(`ruff==0.16.2`). 미사용 import·미정의 이름은 CI 가 막는다.
- 라이브러리 함수는 리포터다 — `"PASS"`/`"FAIL"` 문자열을 반환하거나 박지 않는다(린트 c).
- 금지: `src` 에서 `research` import(a), `storage.py` 밖의 `SELECT … FROM earnings`/`daily_bars*`(d)(g), `supply_demand JOIN stocks`(g2),
  `prop_gate` 없이 만든 `*_gate.py`(f), `config=` 없는 `prop_gate` 호출(e), `require_execution_approval` 없는 주문 API 사용(l),
  `ml_forecast_*` 에서 수급·공매도 열 언급(j).
- 린트 규칙을 고치면 `tests/test_check_guardrails.py` 에 위반 주입 시험을 같이 넣고, 파이프라인 가드를 고치면 `tests/pipeline_mutations*.toml` 을 갱신한다.

## 명령 (검증됨)
- 테스트: `uv run --extra dev pytest -q` — DB·네트워크 불요. fcs 는 `uv run --with numba --extra dev pytest -q`(약 3분).
- 린트: `uv run --extra dev ruff check src/ tests/ research/ scripts/ examples/` (CI 와 같은 범위)
- 가드레일 린트: `uv run python scripts/check_guardrails.py` (CI 단계). 규칙을 고치면 `tests/test_check_guardrails.py` 에
  위반을 주입하는 테스트를 같이 넣는다(통과만 보는 테스트는 규칙이 죽어도 초록이었다 — GUARDRAILS §4.5).
- pre-commit: `uvx pre-commit install` 한 번, 전체 검사는 `uvx pre-commit run --all-files`(CI `pre-commit` 잡과 같다). 훅은 읽기만 한다 —
  ruff-format·공백 정리 같은 고치는 훅을 더하지 않는다(원장 손편집이 된다). ruff 를 올리면 `.pre-commit-config.yaml` 의 `rev` 도 같이 올린다
  (`tests/test_ci_config.py` 가 어긋나면 실패).
- 타입 검사: `uv run --extra dev --with mypy==2.4.1 mypy`(CI `typecheck` 잡, 설정은 pyproject `[tool.mypy]`). mypy 는 extras 에 없다.
  `[[tool.mypy.overrides]]` 의 `ignore_errors` 면제 목록은 줄어들기만 한다 — 새 모듈을 넣지 않는다.
- CI 잡 이름(`pipeline-mutations`·`test (3.11|3.12|3.13)`·`research`·`check-identity`)은 main 의 필수 상태 검사다. 바꾸면 모든 PR 이 막힌다.
- DB(TimescaleDB `kr_quant`, **읽기 전용**): `set -a; . ~/git/quant-airflow/.env; set +a` 뒤 `$KR_QUANT_DB`,
  psycopg2 는 `--extra pg`, 연결은 `con.set_session(readonly=True)`. 수집·스키마 변경은 quant-airflow 소관 — 거기에 요청한다.
- 모의매매 (fcs): `uv run --with numba --extra pg python research/paper/leader_paper.py` — 하루 한 번,
  DB 확정(06:30) 뒤 장 전 07:30~08:50. 세션 시작 때 장부 마지막 날짜를 보고 빠진 거래일이 있으면 돌린다.

## 브랜치·커밋
- **git flow:** 작업 PR(`feat/`·`fix/`·`docs/`·`chore/`)은 `develop` 으로 열고 squash 머지한다. `main` 은 `release/x.y.z`(머지 커밋 뒤 태그 `vx.y.z`)와
  `hotfix/`(머지 뒤 `main` 을 `develop` 에 되돌려 머지)만 받는다. 두 브랜치 모두 ruleset 이 직접 push 를 막고, 필수 검사는 최신 base 에서 통과해야 한다.
- 커밋은 브랜치까지만. push·머지·실주문은 사용자가 명시할 때만.
- `~/git/swing-it` 은 운영 체크아웃이다(quant-airflow 가 `/opt/swing-it:ro` 로 라이브 마운트해 `*_price_adjust` 가 돈다). main 에 두고
  브랜치 작업은 Orca 워크트리(`~/orca/workspaces/swing-it/<이름>`)에서 한다 — 전역 가드가 main 이외 전환·브랜치 생성을 막는다.
- **origin 은 PUBLIC 이다.** 배포북(재현 성적표·적합된 비중·유니버스 문턱처럼 따라 할 수 있는 레시피)은 2026-08-27 에 공개 브랜치에서
  뺐다(`docs/alpha-research.md` §8 끝 — 배포북을 공개 푸시했다가 회수·히스토리 재작성한 사고). **2026-11-21 사용자 결정으로 이 규칙은
  풀렸다** — 개인정보가 없어 fcs 를 공개 origin 에 올린다(`docs/individual-trader-method.md`·`deploy/p1_satellite.json`·`research/paper/` 포함).
- 메시지: English Conventional Commits — `research(prereg|evolve|paper|verdict): …`, `fix(…)`, `perf(…)`, `docs(…)`.
- `perf` 변경은 결과가 비트/바이트 동일함을 확인하고 메시지에 적는다(예 5074842 "결과 같음", da10c58 "바이트 동일").
- 미너비니 책 원본(저작권)·`.orca/` 는 커밋 금지. `.orca/` gitignore 는 main 계열에만 있으니 fcs 에서는 `git add -A` 대신 경로를 지정한다.

## 연구 규율 — 정본 `docs/GUARDRAILS.md` (새 실험 설계 전에 읽는다)
- **사전등록 순서:** 후보·절차·합격 바를 결과 보기 전 문서에 적고 `research(prereg): …(결과 전)` 커밋 → 실행 →
  `(검증 전)` 결과 커밋 → 검증 반영 `정정 G<세대>-<n>` 커밋. 결과를 본 뒤 사전등록 문단은 고치지 않는다 —
  고칠 일이 생기면 새 정정 문단을 쓰고, 결과를 이미 봤는지 공개한다.
- **봉인 구간 2024-01~ 은 20세대에서 소모됐다.** 2024~26 숫자는 "오염, 증거 아님"으로만 쓴다. 설계 선택은
  2017~2023(진화 폴드 1~4 = 2020~23), 깨끗한 확인은 전진 모의매매뿐이다.
- **널 = 같은 메뉴의 무작위 설정**(95 백분위) + 팩터 회귀 알파 t>2. ">0" 바나 순수 노이즈 널은 종목군 기울기로
  10~27% 가 그냥 통과한다(fcs `REVIEW_GA2_B.md`).
- **세대·실험 보고 기본 열:** 비용 1·2배(판정은 2배, 왕복 41.5bp 기준), 상위 5 종목 제거, 노출 맞춘 국면 타이밍
  시장 대조, 연도별, 체결 수, 직전 세대·KOSPI 대비(정정 G22-1).
- 기각된 정의를 같은 KRX 데이터로 파라미터만 바꿔 다시 돌리지 않는다(낚시). 다음은 독립 표본 또는 전진.
- "알파"는 실행 가능한 형태로만 주장한다. 롱온리, 매도 거래세가 포함된 비용, 자본 1~3억(fcs `docs/individual-trader-method.md`)의 시가 주문이 ADV 용량 안이어야 한다.
  손절 폭을 좁혀서 얻은 개선은 의심한다. 갭과 호가 때문에 손절가 그대로 체결되지 않기 때문이다. 실제로 좁은 손절은 대장주를 다 털렸다(21세대 동기).
- 체결 수가 하한에 못 미치면 VOID·판단 불가로 적는다. 거래를 줄여 거래당 숫자를 올리는 방향은 피한다 —
  사용자는 거래 수 × 거래당을 본다.
- 보고·선택은 승률이 아니라 **손익비·기대값**으로 한다(사용자 "승률이 높은 건 중요하지 않아. 난 퀀트야"). 승률이 높은데 손익비 < 1 이면 승자를 일찍 자르는 청산부터 의심한다 — 손절을 좁혀 손익비를 만드는 것은 답이 아니다.
- 비용은 정가로. 수수료 면제·할인·리베이트처럼 관계나 기간에 묶인 조건은 비용 가정에 넣지 않는다. 정가에서 살아남는 전략만 채택한다.
- 브로커 API 동작 가설(파라미터명·체결·트리거 방식)은 문서·로그 추론만으로 실매매 코드에 넣지 않는다 — 실서버 조회 스모크(실주문은 사용자 승인)로 먼저 확인한다. 목 테스트는 파라미터명 오류를 못 잡는다.
- 모의매매 팔(leader_A 등)은 도중에 규칙을 바꾸지 않는다. 바꾸려면 새 팔·새 장부로 사전등록한다.
- 원장(`TRIALS.jsonl`·`RUNS.jsonl`·`research/paper/*.jsonl`)은 코드만 덧붙인다. 손으로 고치지 않는다(`.claude/settings.json` 의 `Edit` deny —
  편집 도구·`sed`·`>>` 리다이렉트를 막고, 파이썬 스크립트의 덧붙이기는 막지 않는다).
- 가격·실적은 정문(`storage.read_prices`·`read_earnings`)으로 읽는다. 직접 SELECT 는 린트 (d)(g) 위반이다.
  fcs 에는 기존 위반이 남아 있다 — 새로 늘리지 않는다.

## 데이터 함정 (kr_quant)
- **IMPORTANT — 애프터마켓 오염:** 2026-09-14 이후 `daily_bars`·`daily_bars_adjusted` 의 고가·저가·종가·거래량에 KRX 애프터마켓
  (16:00~20:00) 체결이 섞였다(NXT 가 아니다 — `price_adjust.AFTERMARKET_FROM` 주석). 시가만 정상이다. 그 날짜를 쓰는 코드는 `swing_it.krx_session.patch_prices`(fcs)로
  분봉 09:00~15:32 정규장을 다시 만든다. 기억에 적혀 있었는데도 모의매매 첫 장부가 오염을 읽었다(730def6).
  `minute_bars.ts` 는 시간대 없는 KST라 `at time zone` 을 걸면 어긋난다(이 실수로 "오진"이라 잘못 판정한 적 있다).
  main 의 `docs/superpowers/specs/2026-10-08-swing-roadmap.md` 에 남은 "오진" 문구는 틀린 것이다.
- **실적 as-of:** `earnings.avail_date` 는 제출 마감일 고정값이라 정기보고서 18% 가 그보다 늦다(미래 정보).
  EPS 값은 max(avail_date, `earnings_disclosures` kind='periodic' rcept_dt) 다음 거래일부터 쓴다.
  이벤트일(서프라이즈·PEAD)은 min(rcept_dt) 다음 거래일이다. 구현: `research/signals/eps_asof.py`(fcs).
  2018Q3 이전에는 정기보고서 날짜가 없어 avail_date 로 돌아간다.
- `trade_value` 단위는 **백만원**이다(ADV 10억 = 1,000; 4f6ef61 배선 오류).
- `supply_demand` 의 주체 열(`individual`·`foreign_`·`institution`·`etc_corp`)은 금액이 아니라 순매매 **수량**이다
  (× 종가는 근사). `flu_rt` 는 등락률 ×100 이다. 네 주체를 더하면 ≈ 0 이라 `etc_corp` 를 빼면 안 된다.
  `institution` 은 세부 합과 다르니 합계 열을 그대로 쓴다. 0 은 "0 또는 미보고"다. 폐지 종목은 기관·외국인만 있고
  나머지는 NULL(0 과 다르다) — 정문 `storage.read_supply_demand`.
- 상장주식수 `shares_outstanding_history` 는 knowledge_date 기준 as-of 로 쓴다. 시총 = 원 종가 × 그 시점 주식수(정정 G21-1).
- 공식 지수 `sector_index`(001=KOSPI, 101=KOSDAQ, 값은 ×100 정수)는 2006-01-02 부터 있다(2026-12-08 확인, 001·101 각 5,161행 —
  예전 이 줄의 "2024-01-26 부터만"은 백필 전 상태다). 시장 대용치를 직접 만들면 공식 지수 수준과 맞춘다
  (재구축 대용이 −4%/년 어긋나 거짓 통과를 낸 적 있다).
- **가격 표에 벤치마크 ETF 가 있다.** 278530·069500·229200(`storage.BENCHMARK_ETFS`)이 2026-10-12 부터 `daily_bars`·`daily_bars_adjusted` 에
  들어왔다. 069500·229200 은 2016-09-05 부터라 일반 종목(2016-09-09~)보다 나흘 앞선다. 날짜열을 합집합으로 만들고 `START_INDEX` 같은
  위치로 격자를 잡으면 4거래일 밀린다 — #20(IFA-2)·#21(RV-1) 재실행의 숫자가 이것으로 바뀌었다(#45). 새 러너는
  `read_prices(exclude_benchmarks=True)` 로 읽고 `storage.leading_thin_dates` 가 빈 목록인지 확인한다. 위치 격자 판정은 시작점 분포를 같이 보고한다.
- 커버리지: 뉴스 표 2023-03~, 공매도 2024-05~ 라 2020~23 설계 창에 못 쓴다. `stocks` 의 업종·시장 구분은 현재 스냅샷이다.

## 실행 환경 함정
- numba 다중 작업자는 `NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1` 환경변수가 필수다. 코드의 `set_num_threads(1)` 은 안 먹어서
  16코어에 스레드 190개가 경합했다(9.7초 → 174초). 긴 계산은 16코어를 작업자로 채운다(사용자 "시피유가 노는데?").
- **`pkill -f`·`pgrep -f "<문자열>"`·`ps | grep "[x]yz"` 금지** — 같은 문자열이 든 내 셸이 죽는다(3회 반복).
  띄울 때 `echo $! > <pidfile>`, 대기는 `kill -0 $(cat <pidfile>)`, 종료도 pidfile 로만 한다.
- 유전자 메뉴 튜플 줄 끝에 sed 로 `# 주석` 을 붙이지 않는다 — 뒤 항목이 주석에 삼켜졌다(2회). 메뉴를 편집한 뒤에는
  `tests/test_pattern_ga_fwm.py`(fcs, 변형별 DIM·GENE_NAMES 해시 회귀)를 돌린다.
- 큰 캐시는 세션 scratchpad 나 `~/of80/` 에 둔다. /tmp 는 할당량(EDQUOT)에 걸렸다 — 만들기 전에 `du` 로 확인한다.
- 긴 실행의 남은 시간은 첫 진행 줄을 실측해서 다시 계산한다(추정이 두 번 틀렸다).

## 사용자 매매 원칙 (규칙·유전자 설계 때)
- 수급 신뢰 순서: 기관 순매수만으로 충분하고 외국인 동반은 요구하지 않는다. 기관 안에서는 투신·연기금(`INST_DETAIL`)을 우선한다.
- 손실은 짧게, 수익은 길게. **시간 손절 금지** — 조건 손절(돌파 실패, 구조선 종가 이탈, MA 이탈)만 쓴다.
- 손실 한도 −5% 는 **비중으로** 건다. 손절 폭을 5% 로 좁히는 게 아니다. 16~20세대가 이를 좁은 % 손절로 옮기는 바람에
  2024~26 대장주를 다 털렸다(fcs META_EVOLUTION.md 21세대 동기).
- 이익 잠금·본전 이동·촘촘한 추적으로 승자를 일찍 자르면 원칙 위반이다(고점 반납도, 털기 손절도 사용자가 차트로 짚은 실수다).
- EPS 상승은 필수 조건이다. GA 유전자로 끄지 않는다. 장중 매매(장중 손절·매도)가 전제다.
- 정석 진입: 급등 뒤 **하락** 쐐기, H0 를 A 로 세고 바닥 D 에서 산다. 상승 쐐기는 오답이다.
- 미너비니 근거는 fcs `research/logs/sepa_explore/MINERVINI_RULES.md`(쪽 번호)와 책 그래프 `~/git/swing-it/data/minervini-graph/`
  (`graphify query`)에서 찾는다. 사용자는 "왠만하면 미너비니를 따라"라고 했다.
- 파라미터 하나를 고정하자는 제안을 반복하지 않는다. 고정·사전등록하는 것은 절차와 합격 바이고, 파라미터는 워크포워드로 굴린다.
  최적화는 확률적이다 — 한 경로의 극값·경계가 아니라 고원을 고르고, 거래별 R 분포로 본다.

## 보고·검증 방식 (사용자가 반복 요구한 것)
- **IMPORTANT — 결과는 차트와 함께, 나오는 즉시 보여준다.** 차트에는 봉·거래량·MA·진입/청산·손절선을 그린다.
  검증 전이라도 '검증 전' 표시로 바로 게시하고, 검증 뒤 같은 URL 을 갱신한다. 긴 실행 중에도 중간 결과를 보여준다.
  그림은 `swing-visualizer` 에이전트가 만들고, 세대 숫자는 `research/logs/sepa_explore/evolution_ledger.json`(fcs)에 쌓는다.
- 실험마다 시니어 퀀트 관점 리뷰(`quant-reviewer`)와 하이쿠 스웜(`haiku-verifier` 10~20개)을 함께 띄운다. 스웜은 거래·사건을
  원 DB 로 개별 재계산한다. 리뷰의 CRITICAL/MAJOR 를 반영하기 전에는 결론을 보고하지 않는다.
  스웜 프롬프트에는 그 엔진의 체결 규약(진입일 모호 처리, data_end, 손절 하한, 2023-01-25 호가 개편 등)을 미리 적는다.
  안 적으면 입자가 규약을 오류로 오판한다. 입자가 짚은 것은 캐시 배열로 직접 다시 확인한다.
- 한 실험(세대) = 한 세션이 기본. 결정·결과는 원장(`evolution_ledger.json`·`META_EVOLUTION.md`(fcs))에 바로 적고 새 세션은 그 파일에서 출발한다. 컨텍스트가 60%를 넘으면 그 파일을 갱신한 뒤 새 세션을 제안한다.
- 세대를 보고할 때는 연대기 표(세대별 숫자, 직전 세대 대비, 시장 대비)를 같이 보인다. 개선 없이 세대만 쌓지 않는다.
  2~3세대가 나아지지 않으면 축을 바꾸거나 멈춤 규칙을 쓴다(사용자 "진화가 아니라 퇴화를 하고 있네").
- 질문으로 멈추지 않는다. 진단 → 계획 → 병렬 에이전트 → 통합까지 스스로 끝낸다. 먼저 기존 판정 문서를 읽어 닫힌 가설은 다시 열지 않는다.

## 뉴스 LLM 판정 (`src/swing_it/news/`)
- 모델은 `claude-haiku-5-5` 만. Haiku 4.5 는 쓰지 않는다(4.5 판정은 quant-airflow DB `legacy` 스키마·daytrade-it `data/legacy/` 보관분).
- 프롬프트 캐싱 의무 — 고정 지시문은 `cache_control` 붙은 `system` 으로, 건마다 다른 부분(기사·종목·이력)만 user 로. 지시문을 기사 뒤에 두지 않는다. 걸렸는지는 `usage.cache_read_input_tokens` 로 확인(5.5 최소 접두 512토큰).
- Batch API 의무 — 동기 `messages.create` 루프로 판정기를 만들지 않는다. 지연이 문제면 먼저 묻는다.
- 5.5 는 thinking 기본 켜짐 → `thinking: {type: "disabled"}`, temperature 는 보내지 않는다.
- `news/judge.py` 가 참고 구현이다(quant-airflow `collectors/news_judge.py` 도 같다 — 배치 원장, create 재시도 금지).

## 문서 위치
- `docs/GUARDRAILS.md` — 연구 정석·완료 정의·사전등록 템플릿. 새 알파나 실험 전에 읽는다.
- `docs/alpha-research.md` · `research/logs/*/VERDICT.md` — 기존 판정 전문. 가설을 세우기 전에 기각 목록을 확인한다.
- `research/TEMPLATE.md` — 실험 파이프라인 규약(src 는 research 를 import 하지 않는다 등).
- (fcs) `research/logs/sepa_explore/META_EVOLUTION.md` — 진화 세대 절차와 세대별 사전등록·결과·정정. 새 세대 전에 마지막 2~3세대를 읽는다.
- (fcs) `research/logs/sepa_explore/` 의 `*_RESULTS.md`·`REVIEW_*.md` — 실험별 결과와 리뷰.
- (fcs) `docs/individual-trader-method.md` — 현재 완결 매매법(코어 지수 ETF + 위성).
- (fcs) `research/paper/` — 모의매매 장부(덧붙이기 전용, `*_VOID_*` 는 무효 보관본).
