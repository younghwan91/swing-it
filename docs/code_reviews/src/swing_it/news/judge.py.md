# `src/swing_it/news/judge.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 1137줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할
(기사, 종목) 쌍을 Anthropic **Message Batches API** 로 판정하는 배치 판정기이자 CLI(`python -m swing_it.news.judge`)다. 스윙 2호(뉴스 지속성) 연구의 LLM 라벨을 만든다. docstring(1~54줄)이 근거로 드는 설계는 다음과 같다.

- 출처: daytrade-it `scripts/eval/judge_batch.py`(브랜치 `research/news-persistence-judge` @ ba0662a) 이식이다. 다음 안전 동작을 그대로 옮겼다(9~11줄).
  - 예산 가드.
  - 재개 가능한 상태 파일.
  - 배치 생성 비재시도(5xx·전송 오류 → `SubmitUncertain`, `--adopt-batch`).
  - 스키마 오류 파일.
  - 입력 해시로 캐시 행 검증.
  - `MAX_ATTEMPTS`.
  - SDK 없이 raw httpx 로 보낸다.
- 모델 고정: `claude-haiku-5-5` 만 받는다(14~15줄, `check_model`). `temperature` 를 보내지 않고 `thinking: disabled` 다. 운영 v2 를 판정한 Haiku 4.5 가 생각하지 않았으므로 그것을 재현하려는 것이다(12~13줄, 204~207줄).
- **판정의 정본은 DB 원장이다**(17~21줄). 배치를 수집할 때마다 quant-airflow `article_judgments` 에 judge 이름(기본 `v2r3-haiku55`)으로 **먼저** 쓰고, 그다음 JSONL 작업 상태를 붙인다. DB 쓰기가 실패하면 그 배치는 처리 완료로 표시하지 않는다.
- 이식하며 바뀐 것(23~36줄):
  - system 프롬프트 캐싱(`cache_control: ephemeral`). 보충 포함 ≈1,044토큰 캐시가 실측됐다.
  - 실측 usage 기반 비용 측정.
  - `estimate_cost` 는 여전히 추정이다.
  - prefilter 는 기본 꺼져 있다.

레포 규칙(`CLAUDE.md` "뉴스 LLM 판정")에 대한 대조:

| 규칙 | 구현 | 판정 |
|---|---|---|
| 모델은 `claude-haiku-5-5` 만 | `PRICES` 키 하나(98), `check_model`(193~196)을 `request_params`(201)·`prices_for`(269)·`BatchJudge.__init__`(396)에서 부른다. CLI 도 따로 검사한다(1077~1078). | 준수 |
| 고정 지시문은 `cache_control` system 으로, 건별 내용은 user 로 | `build_request`(181~187): system 은 `[{"type":"text","text":system,"cache_control":{"type":"ephemeral"}}]`, user 턴은 기사·종목만. | 준수. 단 `--no-addendum` 이면 system 이 최소 캐시 길이(512)보다 짧아 실제로는 캐시되지 않는다(280~281줄이 스스로 적는다). |
| Batch API 의무 | 판정 요청은 `POST /v1/messages/batches` 로만 나간다(515~521). 동기 호출은 무료인 `count_tokens`(490~495)뿐이다. | 준수 |
| `thinking: {type: "disabled"}`, temperature 없음 | `request_params`(199~208). Haiku 5.5 는 effort `high` 이하에서 disabled 를 받는다. 기본 effort 는 `medium` 이다(claude-api 레퍼런스 확인). | 준수 |
| 배치 create 재시도 금지 | 5xx·전송 오류는 재시도 없이 `SubmitUncertain`(522~528)이다. **429 는 재시도한다**(529~534). 근거 주석은 119~123줄에 있다. | 의도된 예외(§6 #10) |
| 가격 | `(0.10, 0.50)` $/M(98). Haiku 5.5 표준가 $0.10/$0.50(프롬프트 100K 토큰 이하)와 같다. 배치 50%·캐시 쓰기 1.25×·읽기 0.1× 다(99~102). | 일치 |

## 2. 공개 API
| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `API` | 상수 | `"https://api.anthropic.com"` | — | 86 |
| `REPO` | 상수 `Path` | 레포 루트(`parents[3]`) | — | 87 |
| `RUNS` | 상수 `Path` | `Path("data/eval/judge_runs")` (**상대 경로**) | — | 90 |
| `ADDENDUM` | 상수 `Path` | `REPO/research/logs/news_persistence_swing/prompt_r3.txt` | — | 92 |
| `MODEL` | 상수 | `DEFAULT_MODEL` | — | 93 |
| `PRICES` | 상수 `dict` | `{"claude-haiku-5-5": (0.10, 0.50)}` | — | 98 |
| `BATCH_DISCOUNT`, `CACHE_WRITE_MULT`, `CACHE_READ_MULT` | 상수 | 0.5, 1.25, 0.1 | — | 99~102 |
| `MAX_ATTEMPTS` | 상수 | 3 | — | 103 |
| `CHUNK` | 상수 | 10,000 요청/배치 | — | 104 |
| `USAGE_FIELDS` | 상수 | usage 토큰 4종 | — | 105 |
| `BudgetExceeded` | 예외(`RuntimeError`) | — | — | 108 |
| `SubmitUncertain` | 예외(`RuntimeError`) | — | — | 112 |
| `UNCERTAIN_SKEW` | 상수 | `timedelta(minutes=10)` | — | 117 |
| `CREATE_429_DELAY`, `CREATE_429_MAX_DELAY`, `CREATE_429_RETRIES` | 상수 | 60s, 600s, 60회 | — | 121~123 |
| `NON_ATTEMPT_ERROR_TYPES` | 상수 `frozenset` | invalid_request/authentication/permission/billing | — | 129 |
| `counts_as_attempt` | 함수 | `(row: dict) → bool` | — | 139 |
| `retry_after_seconds` | 함수 | `(resp: httpx.Response, default: float) → float` | — | 149 |
| `custom_id_of` | 함수 | `(key: str) → str` | — | 157 |
| `build_request` | 함수 | `(pair: dict, model: str, addendum: str\|None = None, cache_system: bool = True) → dict` | `ValueError`(모델), `KeyError`(필수 필드) | 162 |
| `check_model` | 함수 | `(model: str) → None` | `ValueError` | 193 |
| `request_params` | 함수 | `(model: str) → dict` | `ValueError` | 199 |
| `judge_spec` | 함수 | `(model: str, addendum: str\|None) → JudgeSpec` | `JudgeCollision`, `ValueError` | 211 |
| `system_text` | 함수 | `(params: dict) → str` | `KeyError` | 216 |
| `request_input_hash` | 함수 | `(req: dict) → str` | — | 224 |
| `pair_input_hash` | 함수 | `(pair: dict, model: str, addendum: str\|None = None) → str` | — | 230 |
| `cache_row_valid` | 함수 | `(row: dict, pair: dict, model: str, addendum: str\|None = None) → bool` | — | 235 |
| `prices_for` | 함수 | `(model: str) → tuple[float, float]` | `ValueError` | 267 |
| `estimate_cost` | 함수 | `(requests: list[dict], chars_per_token: float, output_tokens: int, cache_hit_rate: float = 1.0) → dict` | `ZeroDivisionError`(chars_per_token=0) | 273 |
| `add_usage` | 함수 | `(total: dict, usage: dict\|None) → None` (in-place) | — | 310 |
| `usage_cost` | 함수 | `(usage: dict, model: str) → float` | `ValueError` | 315 |
| `select_days` | 함수 | `(pairs: list[dict], spec: str) → list[dict]` | `KeyError`(day 없음), `ValueError`(날짜 형식) | 326 |
| `stratified_sample` | 함수 | `(pairs: list[dict], n: int, fields: list[str], seed: int) → list[dict]` | `ValueError`(n<0) | 353 |
| `BatchJudge` | 클래스 | `__init__(*, client: httpx.Client, api_key: str\|None, model: str, cache: Path, errors: Path, state: Path, budget_usd: float, chars_per_token=1.0, est_output_tokens=200, chunk=CHUNK, addendum=None, cache_system=True, cache_hit_rate=1.0, prefilter: PairFilter\|None=None, ledger: JudgmentLedger\|None=None, sleep=time.sleep, log=print)` | `ValueError`(모델) | 374 |
| `BatchJudge.cached_rows` | 메서드 | `() → dict[str, list[dict]]` | JSON 오류 | 426 |
| `BatchJudge.is_cached` | 메서드 | `(pair, rows) → bool` | — | 435 |
| `BatchJudge.usage_log` | 프로퍼티 | `→ Path` (`<run>.usage.jsonl`) | — | 447 |
| `BatchJudge.failure_counts` | 메서드 | `() → Counter[str]` | — | 452 |
| `BatchJudge.count_tokens` | 메서드 | `(req: dict) → int` | `httpx.HTTPStatusError` 등 | 490 |
| `BatchJudge.batches_log` | 프로퍼티 | `→ Path` (`<run>.batches.log`) | — | 497 |
| `BatchJudge.submit` | 메서드 | `(requests: list[dict], keys: dict[str,str], chunk: int) → str` (batch id) | `SubmitUncertain`, `httpx.HTTPStatusError` | 501 |
| `BatchJudge.adopt_batch` | 메서드 | `(batch_id: str) → None` | `ValueError` | 649 |
| `BatchJudge.wait` | 메서드 | `(batch_id: str, first=30.0, cap=600.0) → dict` | HTTP 오류 | 664 |
| `BatchJudge.collect` | 메서드 | `(entry: dict) → tuple[int, int]` (ok, bad) | 원장 예외(`UnmappedKeys`·DB 오류) | 676 |
| `BatchJudge.collect_pending` | 메서드 | `() → dict` (summary) | 같음 | 795 |
| `BatchJudge.run` | 메서드 | `(pairs, *, sample: int, stratify: list[str], seed: int, dry_run=False, calibrate=0, new_run=False, collect_only=False, max_submit=None) → dict` | `BudgetExceeded`, `SubmitUncertain`, `KeyError` | 817 |
| `api_key_for` | 함수 | `(dry_run: bool, calibrate: int, lookup=_api_key) → str\|None` | — | 1005 |
| `main` | 함수 | `(argv: list[str]\|None = None) → None` | `SystemExit` | 1012 |

비공개 헬퍼:
- `_chars(req) → int` (257) — system 평문 + 메시지 글자수.
- `_cached_system(req) → bool` (262) — system 이 `cache_control` 블록인지.
- `_stratum(pair, fields) → tuple[str, ...]` (349) — 층 키. 없는 필드는 `"None"` 이 된다.
- `BatchJudge._load_state` (415) / `_save_state` (420) — 상태 JSON 읽기, tmp→replace 원자적 쓰기.
- `BatchJudge._estimate` (438) — 인스턴스 설정으로 `estimate_cost`.
- `BatchJudge._sibling(suffix)` (441) — `<run>.state.json` → `<run><suffix>`.
- `BatchJudge._append(path, row)` (462) — JSONL 한 줄 덧붙이기(`ensure_ascii=False`).
- `BatchJudge._headers` (469) — `x-api-key`, `anthropic-version: 2023-06-01`. 키가 없으면 `RuntimeError`.
- `BatchJudge._http(method, url, **kw)` (478) — 429/500/502/503/529 에서 지수 백오프(5s→300s, 6회) 재시도. timeout 120s.
- `BatchJudge._record_batch` (540) — batches.log 를 **먼저**, 그다음 상태에 배치를 기록한다.
- `BatchJudge._uncertain` (568) — 불확실한 create 를 기록하고 `SubmitUncertain` 을 던진다(항상 raise).
- `BatchJudge._candidates(entry)` (599) — 최근 배치 목록에서 크기가 같은 미기록 배치를 찾는다.
- `BatchJudge._uncertain_message` (621), `_resolve_uncertain(chunk)` (636).
- `BatchJudge._bank_usage(summary)` (783) — 직전 collect 의 usage 를 요약에 더한다.
- `BatchJudge._finish(run, by_key, summary, *, max_submit)` (933) — 제출 웨이브 + 수집 + 완료 표시.
- `_api_key()` (994) — `ANTHROPIC_API_KEY` 를 읽고, 없으면 `REPO.parent/quant-airflow/.env` 를 파싱한다.

## 3. 데이터 흐름
### 입력
- **쌍 파일**(`--pairs`, JSONL): `swing_it.news.pairs` 가 quant-airflow DB(토스 종목별 피드)에서 만든다. 행 필드는 `key`(`uuid|code`), `code`, `name`, `market`, `sector`, `title`, `body`(요약, 없으면 제목), `summary`, `category`(보통 None), `day`(ISO 날짜), `month`(`YYYY-MM`), `session`(`pre_market`/`intraday`), `published_at`, `related_n` 이다(`pairs.py:29`, `pairs.py:237-244`). 이 모듈은 `key`·`code`·`name`·`title`·`day` 가 있다고 가정한다(`KeyError` 로 실패).
- **판정 캐시**(`judge_runs/<judge>/judgments.jsonl`): `{"key", "input_hash"?, "v2": {...10필드, "score"}}`.
- **오류 파일**(`judge_runs/<judge>/errors.jsonl`): `{"key", "reason", "detail", "batch_id"}`.
- **상태 파일**(`judge_runs/<judge>/<run>.state.json`): `{"run": {seed, sample, stratify, model, system_addendum, cache_system, prefilter, estimate, budget_usd, keys, chunks, created_at, completed}, "batches": [{id, chunk, custom_ids, input_hashes, submitted_at, processed, usage?, measured_usd?}], "uncertain_submits"?: [...], "history": [...]}`.
- **보충 파일**(`--system-addendum`, 기본 `ADDENDUM` = 커밋된 `prompt_r3.txt`).
- **API 키**: 환경변수, 없으면 `../quant-airflow/.env` 의 `ANTHROPIC_API_KEY=` 줄(997~1001). 로그에 찍지 않는다.
- **API 응답**: 배치 생성(`id`), 조회(`processing_status`, `request_counts`, `results_url`, `ended_at`), 결과 JSONL(`custom_id`, `result.type` ∈ succeeded/errored/canceled/expired, `result.message.content`·`usage`, `result.error`).
- **DB**: `JudgmentLedger(connect_db(), spec)` 가 `KR_QUANT_DB` 로 연결하고 `news_articles.id` 키 맵을 읽는다(`judgments_db.py:279-324`). 이 모듈은 kr_quant 가격·수급 표를 읽지 않는다. 단위·NXT 오염 같은 데이터 함정과는 무관하다.

### 처리(`main` → `BatchJudge.run`)
1. **인자·모델 검사**(1071~1078). `--collect-only` 가 아니면 `--pairs`·`--budget-usd`·`--sample` 이 필수다. 모델이 `PRICES` 에 없으면 즉시 종료한다.
2. **보충과 judge 이름**(1079~1086). `read_addendum`(strip) → `judge_spec`(`spec_for_request`, 등록된 judge 정의와 sha256 비교) → `run_dir = RUNS / spec.judge`. 상태·캐시·오류 경로의 기본값은 judge 디렉터리 아래다.
3. **쌍 로드와 날짜 제한**(1089~1097). `select_days`(326~346)는 `A..B` 양끝 포함 또는 쉼표 목록이다. 파일 순서를 유지한다.
4. **재개 판정**(844~857). 미완료 런이 있으면 CLI 의 sample/seed 를 무시하고 `_finish` 로 이어 간다(dry-run 이면 알림만 하고 반환). 완료된 런이 있고 `--new-run` 이 없으면 거부한다.
5. **대상 고르기**(859~879).
   - `unique` 는 키로 중복을 제거한다. 같은 키가 여러 번 나오면 마지막 행이 이긴다.
   - `todo` 는 `failure_counts()[k] < 3` 이면서 유효한 캐시 행(`is_cached` → `cache_row_valid`, 입력 해시 일치)이 없는 쌍이다.
   - 선택적으로 `keep_pair(title, related_n, prefilter)` 를 적용한다.
6. **층화 표본**(880, 353~371). `key` 로 정렬한 뒤 `--stratify` 필드(기본 `month,sector,session`)별로 비례 배분한다(최대 잔여법, 동률은 층 키 오름차순). 시드 고정 `random.Random(seed)` 로 층마다 `sample` 을 뽑고 다시 `key` 로 정렬한다. 파일 순서와 무관하게 결정론적이다.
7. **요청 구성**(881, 162~190). `build_prompt` → `system_with_addendum` 을 거쳐 `{"custom_id": key.replace("|","_"), "params": {model, system(캐시 블록), messages:[user], max_tokens:400, thinking:{type:disabled}}}` 를 만든다.
8. **보정과 추정**(882~902). `--calibrate N` 이면 무료 `count_tokens` 로 글자/토큰 비율을 재고 1.1 로 나눈다(보수 여유). `estimate_cost` 는 배치 할인과 캐시 배수를 넣은 **추정** 달러다.
9. **예산 가드**(903~910). dry-run 은 추정만 보고 반환한다. 추정 > 예산이면 `BudgetExceeded`, 고른 쌍이 없으면 종료한다.
10. **런 영속화**(911~930). 첫 제출 **전에** keys·chunks(`CHUNK` 단위)·인자를 상태 파일에 쓴다. 이전 완료 런은 `history` 로 옮긴다.
11. **제출 웨이브**(`_finish` 933~975).
    - 이미 배치가 있는 청크는 건너뛴다.
    - 남은 청크는 **저장된 런의** addendum·cache_system 으로 요청을 다시 만든다(951~954). 오늘의 CLI 플래그를 쓰지 않는다.
    - 남은 추정을 **오늘의 예산**과 비교한다(964~968).
    - `--max-submit` 만큼만 보내고, 청크마다 `_resolve_uncertain` → `submit` 순서로 처리한다.
12. **제출**(`submit` 501~538). POST 는 한 번이다.
    - 전송 오류나 5xx 면 `_uncertain` 이 상태와 batches.log 에 시도를 기록하고 `SubmitUncertain` 을 던진다.
    - 429 는 `retry-after`(없으면 60s→600s 지수)로 최대 60회 다시 보낸다.
    - 그 밖의 4xx 는 `raise_for_status` 로 실패한다.
    - 성공하면 `_record_batch` 가 batches.log 에 먼저 덧붙이고, 그다음 상태에 기록한다.
13. **수집**(`collect` 676~781). 순서는 다음과 같다.
    - `wait` 로 `ended` 까지 폴링한다(30s → ×1.5 → 상한 600s).
    - `results_url` 을 전체 다운로드한다.
    - 결과마다 usage 를 먼저 적립한다. 스키마 오류 응답도 과금되기 때문이다.
    - 비성공 결과는 오류 행으로 보낸다. 성공 결과는 `parse_features` 해서 캐시 행(`input_hash` 는 **제출 당시** 해시) 또는 스키마 오류 행으로 보낸다.
    - 결과가 없는 custom_id 는 `missing_result` 로 남긴다.
    - **원장 `record` 를 먼저** 부르고(실패하면 예외가 나고 파일은 그대로 둔다), 그다음 캐시·오류·usage JSONL 을 덧붙이고, 상태에 `processed=True`·usage·`measured_usd` 를 쓴다.
    - 원장의 `judged_at` 은 배치 `ended_at`, `judged_at_exact=True` 다.
14. **완료 판정**(982~991). 모든 청크에 배치가 있으면 `run.completed=True` 로 표시한다.

### 출력
- 반환 summary dict. 주요 키는 `resumed`, `submitted`, `succeeded`, `failed`, `prefiltered`, `pairs`, `cached`, `eligible`, `sample`, `estimate`, `remaining_estimate`, `usage`, `measured_usd`, `chunks_left`, 그리고 상황에 따라 `pending_run`·`refused`·`over_budget`·`collect_only` 다. `main` 이 JSON 으로 출력한다.
- 부수효과
  - **DB 쓰기**: quant-airflow `judges`(처음 한 번 등록), `article_judgments` UPSERT. 성공 행은 덮지 않는다(`judgments_db.py:164`).
  - 파일 덧붙이기: `judgments.jsonl`, `errors.jsonl`, `<run>.usage.jsonl`, `<run>.batches.log`.
  - 파일 덮어쓰기: `<run>.state.json`(tmp → replace).
  - 네트워크: `api.anthropic.com` 의 `/v1/messages/batches`(POST·GET·목록·results), `/v1/messages/count_tokens`.
  - **과금**: 배치 생성 시점부터 발생한다.
- 날짜와 as-of: `select_days` 는 쌍의 `day` 문자열만 본다. 판정 시각 `judged_at` 은 결과를 알 수 있게 된 배치 종료 시각이다. 하류 백테스트가 "판정을 언제 알 수 있었나" 를 쓸 때 이 값이 기준이다. 기사 발행 시각과는 별개다.

```
--pairs JSONL ─select_days─> pairs ─dedupe(key)─> unique
                                   │  failure_counts(<3) & !is_cached(input_hash)
                                   │  [--prefilter keep_pair]
                                   v
                     stratified_sample(month,sector,session; seed)
                                   │ build_request (v2 system+r3, cache_control, thinking off, max_tokens 400)
                                   v
              estimate_cost ──> budget gate ──> state.run 저장(keys, chunks)
                                   │
           _finish: chunk별 _resolve_uncertain ─> submit (POST 1회; 429만 재시도)
                                   │ batches.log → state.batches
                                   v
           collect: wait(poll) ─> results JSONL ─> usage / parse_features
                                   │
                    ledger.record (DB article_judgments, 먼저)
                                   │ 성공 시에만
                                   v
      judgments.jsonl · errors.jsonl · usage.jsonl 덧붙이기 ─> state.processed=True
```

## 4. 의존 관계
- 내부 import
  - `swing_it.news.judgments_db`: `JudgmentLedger`, `connect_db`, `spec_for_request` (72).
  - `swing_it.news.prefilter`: `PairFilter`, `add_filter_args`, `filter_from_args`, `keep_pair` (73).
  - `swing_it.news.prompt`: `_MAX_OUTPUT_TOKENS`, `_SYSTEM`, `DEFAULT_MODEL`, `SchemaError`, `build_prompt`, `judgment_input_hash`, `parse_features`, `read_addendum`, `system_with_addendum` (74~84).
- 외부 import: `httpx`(pyproject `httpx>=0.27`, SDK 대신 쓴다는 주석은 `pyproject.toml:22-24`). 표준 라이브러리는 `argparse`, `datetime`, `json`, `os`, `random`, `sys`, `time`, `collections.Counter`, `dataclasses.asdict`, `pathlib`.
- 이 파일을 쓰는 곳(grep)
  - `src/swing_it/news/import_legacy.py:55` — `counts_as_attempt` (지연 import. 순환이 없다는 주석이 있다).
  - `tests/test_news_judge.py:14-28` (모듈 전체 + 공개 함수 다수), `:605`(`api_key_for`).
  - `tests/test_news_judgments_db.py:17` — `judge_spec`, `request_params`.
  - CLI 문서 참조: `research/logs/news_persistence_swing/VERDICT.md:122` (`python -m swing_it.news.judge ... --run stage2`), `src/swing_it/news/__init__.py:9`.
  - 코드 호출자는 총 3개 파일(src 1, tests 2)이다. `research/experiments/news_persistence_swing.py` 는 이 모듈을 import 하지 않고 원장(`judgments_db.read_judgments`)만 읽는다(`:40`).

## 5. 함수별 심층 리뷰

### `counts_as_attempt` (139~146)
- `reason != "errored"` 면 항상 시도로 센다(schema, missing_result, **expired, canceled** 포함). errored 는 `detail.error.type` 이 `NON_ATTEMPT_ERROR_TYPES` 에 없을 때만 시도다.
- 결과 구조 전제는 `result.error = {"type":"error","error":{"type":"invalid_request_error",...}}` 다. Batches 결과의 errored 형식(`result.error.error.type`)과 맞는다. claude-api 레퍼런스 `python/claude-api/batches.md` 의 `result.result.error.error` 로 확인했다. 테스트(`tests/test_news_judge.py:307-308`)도 같은 모양을 쓴다.
- 발견
  - `expired`(24시간 안에 처리되지 않음)와 `canceled` 는 모델이 답하지 않은 결과다. 그런데 주석(142줄 "the model did answer (or the batch did)")과 달리 시도로 센다. 원장에도 오류 행으로 들어간다(733~734). 배치가 세 번 만료된 쌍은 영구히 제외된다. 레퍼런스는 expired 를 "resubmit" 대상으로 다룬다. → §6 #4.
  - `invalid_request_error` 는 계정 거절(크레딧 부족)도 포함하지만, 그 쌍의 요청 자체가 잘못된 경우도 포함한다. 후자는 영원히 시도로 세지 않으므로 새 표본마다 다시 뽑힌다. 과금은 없다. → §6 #15(Info).

### `retry_after_seconds` (149~154)
- 헤더가 없거나 파싱되지 않으면 `default` 를 쓰고, 값이 있으면 최소 1초다. HTTP-date 형식은 float 변환에 실패해 `default` 로 간다. 의도된 동작이다(`tests/test_news_judge.py:667`).

### `custom_id_of` (157~159)
- `uuid|code` → `uuid_code`. uuid(36) + 1 + 종목코드(6) = 43자로 64자 제한 안이다. 영숫자 신규 종목코드도 패턴 `^[a-zA-Z0-9_-]+$` 를 만족한다. uuid 형식 덕에 `_` 와 `|` 가 충돌할 수 없다.

### `build_request` (162~190)
- `build_prompt` 에 쌍 필드를 넘긴다. `body=pair.get("body") or ""`, `market`·`sector`·`category` 는 `.get` 이다. 필수 필드는 `code`·`name`·`title`·`key` 다.
- `cache_system=True` 면 system 을 한 블록 + `cache_control: ephemeral`(5분 TTL)로 보낸다. 모델이 읽는 텍스트는 평문과 같다.
- `**request_params(model)` 가 `max_tokens`·`thinking` 을 넣는다. temperature·top_p 같은 샘플링 인자는 없다. API 버전 `2026-10-21` 로 옮겨도 깨질 필드가 없다.

### `check_model` / `request_params` / `judge_spec` (193~213)
- `request_params` 가 judge 정의의 `params` 부분이다. `judgments_db.V2R3_HAIKU55.params` 와 같아야 `spec_for_request` 가 맞는 judge 를 찾는다(`tests/test_news_judgments_db.py:41`).
- `judge_spec` 은 등록된 정의(`KNOWN_JUDGES`)에 없는 보충을 주면 `JudgeCollision` 을 던진다. 새 보충으로 판정하려면 `JudgeSpec` 을 먼저 정의해야 한다. 원장 오염을 막는 의도된 마찰이다. 이 검사는 dry-run 에서도 돈다(1080).

### `system_text` / `request_input_hash` / `pair_input_hash` (216~232)
- 블록 목록이면 `type=="text"` 블록의 `text` 를 이어 붙인다. 이 덕에 캐싱 블록과 평문의 해시가 같다(`tests/test_news_judge.py:787`).
- `pair_input_hash` 는 `cache_system` 기본값 True 로 요청을 만든 뒤 해시를 낸다. 평문으로 되돌리므로 결과는 같다.

### `cache_row_valid` (235~254)
- 빈 행은 항상 무효다(248~249). `cache.get(key, {})` 로 찾는 호출자가 레거시 분기에 빠져 "판정됨" 으로 오인하는 것을 막는다(`tests/test_news_judge.py:745`).
- `input_hash` 가 있으면 현재 요청 해시와 같은지 본다. 모델·system·user 가 하나라도 바뀌면 다시 판정한다.
- 레거시 행(해시 없음)은 "`body=summary` 로 만든 옛 입력 해시 == 현재 해시" 일 때 유효하다. 이때 **두 해시 모두 현재 model·addendum 으로 계산**한다. 그래서 레거시 행이 어떤 모델·보충으로 판정됐는지는 검증하지 않는다. 쌍에 `summary` 필드가 없으면 `legacy is pair` 라서 무조건 True 다. 기본 경로에서는 캐시 파일이 judge 디렉터리 단위라 섞이지 않는다. `--cache` 로 다른 judge 의 캐시를 가리키면 레거시 행이 그대로 통과한다. → §6 #5.

### `estimate_cost` (273~307)
- 입력 토큰은 전체 글자수 ÷ `chars_per_token` 이다. 캐싱 요청이면 system 토큰을 떼어, 첫 요청은 쓰기(1.25×)로, 나머지 `rest` 개는 `cache_hit_rate` 비율만큼 읽기(0.1×)로, 나머지는 쓰기로 계산한다. 출력은 요청 수 × `est_output_tokens` 다. 마지막에 배치 할인 0.5 를 곱한다.
- 경계값
  - `requests=[]` 면 0 달러다(`MODEL` 가격으로 계산하지만 토큰이 0).
  - `chars_per_token=0` 이면 `ZeroDivisionError` 다.
  - `cache_hit_rate` 범위를 검증하지 않는다. 1 을 넘거나 음수면 쓰기·읽기 계산이 음수가 될 수 있다.
- 기본값의 보수성은 섞여 있다. 글자/토큰 1.0(실측 ~1.3)과 출력 200(실측 ~97)은 과대 추정이고, 캐시 적중 1.0 은 낙관적이다. 배치는 동시에 처리돼 캐시 적중이 보장되지 않는다(279~280줄 docstring). → §6 #13(Info).
- system 이 최소 캐시 길이보다 짧으면(`--no-addendum`) 실제로는 캐시되지 않는다. 그 경우 추정은 0.1× 읽기를 가정하므로 과소 추정이 된다. docstring 이 스스로 밝힌다(280~281).

### `add_usage` / `usage_cost` (310~323)
- `usage_cost` 는 `input + cache_creation×1.25 + cache_read×0.1` 에 입력 단가, `output` 에 출력 단가를 곱하고 배치 할인을 적용한다. Haiku 5.5 의 100K 초과 프롬프트 단가($0.50/$2.50)는 반영하지 않는다. 쌍당 ~2K 토큰이라 해당이 없다.

### `select_days` (326~346)
- 범위는 양끝을 포함한다. 쉼표 목록은 빈 항목을 무시한다. `day` 가 없는 행은 `KeyError` 다(의도, 333줄). 순서를 유지한다. 날짜 형식이 틀리면 `ValueError` 다.

### `stratified_sample` (353~371)
- `n >= len` 이면 전부를 키 순서로 돌려준다.
- 배분: `quota = n·|s|/total`, 내림 뒤 남는 몫(`rest`)을 소수부 큰 순(동률은 층 키)으로 1씩 준다. `alloc ≤ |s|` 가 보장된다(`q < |s|`).
- 경계값
  - `n=0` 이면 빈 목록이다.
  - `n<0` 이면 `int(q)` 가 음수가 되어 `rng.sample` 이 `ValueError` 를 낸다. CLI 는 `--sample` 부호를 검증하지 않는다.
  - 층 필드가 없는 쌍은 `"None"` 층에 모인다.
- 표본은 **아직 판정되지 않은 쌍** 위에서 비례 배분된다. 모집단 비례가 아니다. 이전 웨이브가 특정 달을 많이 판정했다면 남은 표본은 다른 달 쪽으로 기운다. 사전등록 설계상의 성질이고 버그는 아니다.

### `BatchJudge.__init__` / 로컬 파일 (374~465)
- `_save_state` 는 `with_suffix(".tmp")` 로 쓴 뒤 `replace` 한다. 원자적 교체지만 fsync 는 하지 않는다. `x.state.json` 이면 tmp 이름은 `x.state.tmp` 다.
- `cached_rows` 는 키별로 행 목록을 모은다(같은 키의 행이 여러 개일 수 있다). 파일은 기본 인코딩으로 연다(`open()`). `_append` 는 `ensure_ascii=False` 로 한글을 그대로 쓴다. 비 UTF-8 로캘에서 돌면 인코딩이 어긋날 수 있다. Python 3.11 의 C 로캘 강제 변환 덕에 실제 위험은 낮다.
- `failure_counts` 는 `(key, batch_id)` 로 중복을 제거한 뒤 시도로 세는 행만 센다. 같은 배치를 두 번 수집해 오류 행이 중복돼도 한 번만 센다(`tests/test_news_judge.py:364`).

### `BatchJudge._http` (478~488)
- 429·500·502·503·529 에서 5s → 10 → … → 300s 상한으로 6회까지 시도한다. 마지막 시도면 `raise_for_status` 다. `retry-after` 헤더는 쓰지 않는다(`submit` 만 쓴다).
- **`httpx.TransportError`(연결 끊김, ReadTimeout 등)는 잡지 않는다.** 이 함수는 `wait` 폴링(667), 결과 다운로드(685), 목록(602), `adopt_batch`(651), `count_tokens`(494)가 공유한다. 수 시간짜리 폴링 중 한 번의 네트워크 순간 장애로 프로세스가 traceback 과 함께 죽는다. `main` 은 `BudgetExceeded`·`SubmitUncertain` 만 잡는다(1131). 상태가 보존되므로 같은 명령으로 재개할 수 있고 이중 과금은 없다. 그래도 무인 실행이 멈춘다. GET 은 멱등이라 재시도해도 안전하다. → §6 #2.

### `BatchJudge.submit` (501~538)
- 루프 구조
  - 전송 오류: `_uncertain(...)` 이 항상 raise 하므로 526줄 `AssertionError` 는 도달하지 않는다.
  - 5xx: 529·503 포함 모두 `_uncertain` 이다(527~528).
  - 429: 대기 뒤 같은 본문으로 다시 POST 한다.
  - 마지막: 429 가 60회 계속되면 `raise_for_status` 다.
  - 그 밖의 4xx(400 크기 초과, 401 등): `raise_for_status` 다(535). 아무것도 만들어지지 않는다.
- 전송 오류에는 요청이 서버에 닿기 전의 `ConnectError` 도 들어간다. 확실히 생성되지 않은 경우까지 "불확실" 로 다룬다. 보수적인 방향이라 문제가 없다.
- 429 재시도는 레포 규칙 "create 재시도 금지" 의 문자 그대로와 어긋난다. 근거는 119~123줄 주석(429 = 거절, 큐에 들어가지 않고 과금 없음)이고 테스트도 있다(`tests/test_news_judge.py:636`, `:653`). → §6 #10(Info).
- 요청 본문은 10,000건 × ~3KB ≈ 30MB 로 256MB 제한 안이다. timeout 120s 는 업로드 시간에도 적용된다.

### `_record_batch` / `_uncertain` / `_candidates` / `_resolve_uncertain` (540~647)
- `_record_batch`: 배치 id 를 batches.log 에 **먼저** 덧붙인다(544~548). 상태 저장이 실패해도 과금된 배치 id 가 남는다. 그 청크의 `uncertain_submits` 항목을 지운다.
- `_uncertain`: 시도를 batches.log 와 상태에 남기고 후보 목록을 조회한 뒤 raise 한다.
- `_candidates`
  - `GET /v1/messages/batches?limit=100` **첫 페이지만** 본다.
  - 상태에 기록된 id 와 `attempted_at − 10분` 이전 생성 배치를 제외한다. `request_counts` 합이 청크 요청 수와 같으면 후보로 본다.
  - 목록 조회가 실패하면 `None` 이고, 재실행이 거부된다. 안전한 쪽이다.
  - 같은 계정에서 다른 런(다른 judge·다른 상태 파일)이 같은 크기(대개 `CHUNK`=10,000)의 배치를 만들었다면 후보로 잡혀 재제출이 막힌다. 거짓 양성이지만 이것도 안전한 쪽이다.
- `_resolve_uncertain`: 후보가 있거나 조회에 실패하면 거부하고, 후보가 없을 때만 재제출한다. 서버 쪽 목록 반영이 늦어 방금 만들어진 배치가 아직 보이지 않으면 이중 제출될 수 있다. 원리상 피할 수 없고, 10분 경과 뒤 재실행하면 위험이 줄어든다.

### `BatchJudge.adopt_batch` (649~662)
- 배치를 조회해 `request_counts` 합을 구하고, 이미 기록된 id 면 거부한다. 같은 크기의 불확실 create 가 정확히 하나일 때 그 청크로 기록한다.
- **생성 시각(`created_at ≥ attempted_at − UNCERTAIN_SKEW`)과 custom_id 일치는 확인하지 않는다.** `_candidates` 가 거짓 양성으로 다른 런의 10,000건 배치를 후보로 보여 주면, 운영자가 그 id 를 채택할 수 있다. 그러면 `collect` 의 결과 custom_id 가 `keys` 에 하나도 없어 전부 건너뛰고(714~716), 10,000쌍이 모두 `missing_result` 오류가 된다. 이 오류 행은 시도 1회로 세지고 **DB 원장에 오류 행으로 기록**된다(754~757). 그 배치는 `processed=True` 로 닫히고 원래 청크는 "제출됨" 으로 남아 다시 보내지지 않는다. 실제로 판정되지 않은 쌍이 런에서 빠진다. → §6 #3.

### `BatchJudge.wait` (664~674)
- `ended` 까지 무기한 폴링한다. Batches 는 24시간 뒤 만료되어 `ended` 가 되므로 사실상 상한이 있다. `canceling` 상태도 그냥 기다린다.

### `BatchJudge.collect` (676~781)
- 핵심 순서(679~682): 메모리 수집 → 원장 → 파일 → 상태다. 원장 실패 시 파일과 상태를 건드리지 않는다는 것을 테스트가 확인한다(`tests/test_news_judge.py:928`).
- usage 는 응답이 있는 모든 결과(스키마 오류 포함)에서 파싱 **전에** 적립한다(719~728). 결과별 행은 usage.jsonl 로 간다.
- 비성공 결과(729~736)는 오류 행으로 간다. 시도로 세는 것만 원장에 넣는다. 계정 거절은 원장에 넣지 않는다.
- 성공 결과
  - text 블록만 이어 붙인다(737~738). `stop_reason` 은 보지 않는다. `max_tokens` 잘림이나 `refusal` 은 JSON 이 없거나 깨져 `SchemaError` 로 귀결된다. 원인이 오류 문자열에만 남고 구조화되지 않는다. → §6 #12(Info).
  - 캐시 행의 `input_hash` 는 상태에 저장된 **제출 당시** 해시다(747~749). 해시 이전 상태 파일이라 해시가 없으면 캐시 행에 해시가 없고 원장에도 넣지 않는다(703~704).
- 재수집 멱등성: 원장 기록 뒤 파일 덧붙이기 도중 실패하면 다음 실행이 같은 배치를 다시 수집한다. 원장은 UPSERT 라 성공 행이 덮이지 않는다(`judgments_db.py:164`). `judgments.jsonl`·`errors.jsonl`·`usage.jsonl` 에는 중복 행이 생긴다. 캐시와 실패 집계는 중복에 견디지만, `usage.jsonl` 합계를 직접 더하면 과대 계산된다. 상태의 `usage` 는 재계산된 값으로 덮인다.
- **DB 와 JSONL 의 불일치 가능성**: 같은 judge 에서 쌍의 입력(본문)이 바뀌어 다시 판정되면 JSONL 에는 새 해시 행이 붙는다. 원장 UPSERT 는 `WHERE article_judgments.output IS NULL` 이라(`judgments_db.py:164`) 기존 성공 행(옛 해시)을 그대로 둔다. 정본인 DB 에 옛 입력의 판정이 남고, 새 판정은 조용히 버려진다(과금은 됐다). → §6 #8.
- `judged_at` 은 `ended_at` 이고, 없으면 현재 UTC 다.

### `collect_pending` / `_bank_usage` (783~815)
- `_last_usage` 는 `collect` 가 설정하고 `_bank_usage` 가 비운다. `getattr` 기본값 덕에 collect 전에 불려도 안전하다.
- `collect_pending` 은 미처리 배치만 수집하고 아무것도 제출하지 않는다.

### `BatchJudge.run` (817~931)
- 재개 경로(846~853)는 CLI 의 sample/seed/stratify 를 무시하고 저장된 런을 따른다.
- 새 런(`--new-run`)은 이전 `run`·`batches` 를 `history` 로 옮긴다. `uncertain_submits` 는 새 상태로 옮기지 않는다. 이전 런이 완료됐다면 모든 청크가 기록됐고 `_record_batch` 가 해당 불확실 항목을 지웠으므로 남은 것이 없다. 안전하다.
- `--collect-only` 는 842줄에서 dry-run 확인보다 먼저 반환 경로로 간다. `--collect-only --dry-run` 조합이면 `api_key_for(dry_run=True, calibrate=0)` 가 None 을 돌려주고(1101), 원장도 None 이다(1115). 미처리 배치가 있으면 첫 HTTP 에서 `_headers` 가 `RuntimeError("ANTHROPIC_API_KEY not set")` 를 낸다(471). 우연히 안전하다. 만약 키가 주어졌다면 원장 없이 수집하고 `processed=True` 로 닫아 DB 에 영영 기록되지 않았을 것이다. → §6 #11.
- 예산은 **런 단위 추정**으로만 막는다. 실측 `measured_usd` 를 누적해 예산과 비교하지 않는다. `--new-run` 을 반복하면 런마다 전체 예산이 새로 주어진다. 사람이 런을 시작한다는 전제의 설계다.

### `BatchJudge._finish` (933~991)
- 재개 시 요청은 **저장된 런의** `system_addendum`·`cache_system`·`model` 로 만든다(951~954, 테스트 `:842`). 그런데 원장(`self.ledger`)의 judge 정의는 `main` 이 **오늘의 CLI 인자**로 만든다(1080, 1115). 기본 경로에서는 상태 파일이 `RUNS/<CLI judge>/` 아래라서 다른 judge 의 런을 열 일이 없다. 그러나 `--state PATH` 로 다른 보충의 런 상태를 지정하면 v2r3 입력으로 판정한 결과가 `v2-haiku55` 이름으로 원장에 기록된다. `JudgmentLedger.record`(`judgments_db.py:307-324`)는 `input_hash` 가 spec 과 맞는지 검증하지 않는다. → §6 #1.
- 청크 키가 `--pairs`(또는 `--days` 로 제한한 쌍)에 없으면 `KeyError` 로 크게 실패한다(946~950). 의도된 동작이다.
- `del remaining, wave`(976)로 큰 요청 목록을 폴링 전에 해제한다.

### `_api_key` / `api_key_for` (994~1009)
- `REPO.parent / "quant-airflow" / ".env"`: 운영 체크아웃(`~/git/swing-it`)이면 `~/git/quant-airflow/.env` 로 맞다. 워크트리(`~/git/.harness-wt/swing-it/<name>`)에서는 `~/git/.harness-wt/swing-it/quant-airflow/.env` 가 되어 존재하지 않고, 환경변수만 쓰게 된다. → §6 #7.
- `.env` 파싱은 `KEY=` 로 시작하는 줄만 본다. `export ANTHROPIC_API_KEY=…` 형식은 못 읽는다. 키를 출력하지는 않는다.
- `api_key_for`: dry-run 이면 `--calibrate` 일 때만 키를 준다. 그래서 dry-run 은 배치를 만들 수 없다(`tests/test_news_judge.py:604`).

### `main` (1012~1133)
- `RUNS` 는 **cwd 기준 상대 경로**다(90). 반면 `ADDENDUM` 은 `REPO` 절대 경로다(92). 레포 루트가 아닌 곳에서 실행하면 빈 상태·캐시에서 출발해, 이미 판정된 쌍을 새 표본으로 다시 판정한다(예산 한도 안에서 중복 과금). DB 원장은 첫 성공을 유지하므로 결과는 버려진다. → §6 #6.
- `--days` 가 아무 쌍도 고르지 못하면 `ap.error` 다.
- dry-run 이 아니면 원장 연결이 필수다. 연결에 실패하면 시작 시점에 실패한다(1114~1115). 과금 전에 실패하므로 좋은 순서다.
- 동시 실행 잠금이 없다. 같은 상태 파일로 두 프로세스를 동시에 돌리면 같은 청크를 두 번 제출할 수 있다. → §6 #14(Info).

## 6. 발견 사항 요약
| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/news/judge.py:951-954`, `:1080`, `:1115`; `src/swing_it/news/judgments_db.py:307-324` | 재개는 저장된 런의 보충으로 요청을 만들지만, 원장 judge 는 오늘의 CLI 인자로 정해진다. `--state` 로 다른 보충의 런을 열면 판정이 다른 judge 이름으로 정본 DB 에 기록된다. `record` 는 `input_hash` 와 spec 의 정합을 검증하지 않는다. | `_finish` 시작 시 `judge_spec(run["model"], run["system_addendum"]).judge == self.ledger.spec.judge` 를 단언한다. 또는 런에 judge 이름을 저장해 비교한다. 위반을 주입하는 테스트를 더한다. |
| 2 | Medium | `src/swing_it/news/judge.py:478-488` (사용처 `:667`, `:685`) | `_http` 가 `httpx.TransportError` 를 재시도하지 않는다. 수 시간 폴링·결과 다운로드 중 순간 장애 한 번에 프로세스가 죽는다(`main` 은 `:1131` 에서 두 예외만 잡는다). 재개할 수 있고 이중 과금은 없지만 무인 실행이 멈춘다. | 멱등 GET 에 한해 `TransportError` 를 같은 백오프로 재시도한다. POST create 는 지금처럼 `submit` 이 따로 처리한다. |
| 3 | Medium | `src/swing_it/news/judge.py:649-662`, `:714-716`, `:754-757` | `adopt_batch` 는 요청 수만 맞춰 본다. 생성 시각 창과 custom_id 는 확인하지 않는다. `CHUNK`=10,000 이라 다른 런의 배치를 잘못 채택하기 쉽다. 그러면 1만 쌍이 전부 `missing_result` 시도로 세지고 원장에 오류 행으로 쓰이며, 원래 청크는 다시 제출되지 않는다. | 채택 시 `created_at ≥ attempted_at − UNCERTAIN_SKEW` 를 검사한다. `collect` 에서 결과 custom_id 가 기대 키와 하나도 겹치지 않으면 기록하지 말고 예외를 던진다. |
| 4 | Low | `src/swing_it/news/judge.py:141-142`, `:729-734` | `expired`·`canceled` 결과를 판정 시도로 세고 원장 오류 행으로 쓴다. 모델이 답하지 않았는데도 세 번 만료되면 그 쌍이 영구 제외된다. 주석 "the model did answer" 와도 어긋난다. | `expired`·`canceled` 를 비시도로 분류한다(원장 기록 제외). `NON_ATTEMPT_ERROR_TYPES` 처럼 `NON_ATTEMPT_RESULT_TYPES` 를 둔다. |
| 5 | Low | `src/swing_it/news/judge.py:253-254` | 레거시(해시 없음) 캐시 행 검증이 두 해시를 모두 현재 model·addendum 으로 계산한다. 어떤 judge 의 행인지는 보지 않는다. `summary` 가 없는 쌍이면 무조건 유효다. `--cache` 로 다른 judge 캐시를 가리키면 잘못 건너뛴다. | 레거시 행은 기본 judge 디렉터리에서만 인정하거나, 레거시 행 허용을 플래그로 명시하게 한다. |
| 6 | Low | `src/swing_it/news/judge.py:90` | `RUNS` 가 cwd 상대 경로다(`ADDENDUM` 은 절대 경로). 다른 디렉터리에서 실행하면 빈 상태·캐시로 시작해 이미 판정한 쌍을 다시 과금 판정한다. | `RUNS = REPO / "data" / "eval" / "judge_runs"` 로 바꾼다. |
| 7 | Low | `src/swing_it/news/judge.py:997` | `.env` 탐색이 `REPO.parent/quant-airflow` 다. `~/git/.harness-wt/` 워크트리에서는 경로가 없어 조용히 환경변수만 쓴다. `export ` 접두는 파싱하지 못한다. | `connect_db` 와 같은 로더(`storage.load_env_db` 방식)를 쓰거나 경로를 설정으로 받는다. |
| 8 | Low | `src/swing_it/news/judge.py:746-752`; `src/swing_it/news/judgments_db.py:164` | 같은 judge 에서 입력이 바뀐 쌍을 다시 판정하면 JSONL 에는 새 해시 행이 붙는다. 그러나 원장 UPSERT 가 기존 성공 행을 보존해서 정본 DB 에는 옛 입력의 판정이 남는다. 새 판정은 과금되고 버려진다. | 재판정 대상(`is_cached` 거짓 + 원장에 다른 해시 성공 행)을 실행 전에 경고하거나, 원장 정책(해시가 다르면 갱신)을 judgments_db 소관으로 결정한다. |
| 9 | Info | `src/swing_it/news/judge.py:602` | 불확실 create 후보 조회가 `limit=100` 첫 페이지뿐이다. 10분 창 안에 100개를 넘는 배치가 만들어질 일은 드물다. | 필요하면 `has_more`·`after_id` 로 창 안을 끝까지 넘긴다. |
| 10 | Info | `src/swing_it/news/judge.py:529-534` | 배치 create 의 429 를 재시도한다. 레포 규칙 "create 재시도 금지" 의 문자와 다르다. 근거(429 = 거절, 미생성·미과금)는 `:119-123` 에 문서화돼 있고 테스트가 있다. | 레포 `CLAUDE.md` 규칙에 "429 제외" 를 명시해 규칙과 코드를 일치시킨다. |
| 11 | Low | `src/swing_it/news/judge.py:842-843`, `:1101`, `:1115` | `--collect-only --dry-run` 이면 dry-run 검사 전에 수집 경로로 들어간다. 원장은 None 이다. 키가 None 이라 `_headers` 에서 `RuntimeError` 로 멈춘다. 우연히 안전한 것이고, 키가 주어지면 원장 없이 `processed=True` 로 닫힐 수 있는 구조다. | `main` 에서 두 플래그 조합을 `ap.error` 로 거절하거나, `collect` 에서 `ledger is None` 이면 처리 완료 표시를 금지한다. |
| 12 | Info | `src/swing_it/news/judge.py:737-745` | `stop_reason`(`max_tokens`·`refusal`)을 보지 않는다. 잘림·거절이 모두 일반 `schema` 오류로 기록되어 원인 집계가 어렵다. | 오류 행에 `stop_reason` 을 함께 남긴다. |
| 13 | Info | `src/swing_it/news/judge.py:1028`, `:273-307` | 추정의 `--cache-hit-rate` 기본 1.0 은 낙관적이다. 다른 기본값(글자/토큰 1.0, 출력 200)은 보수적이다. `cache_hit_rate` 범위도 검증하지 않는다. 실측 비용이 남으므로 영향은 추정 단계에 한정된다. | 기본값을 실측 적중률 근처로 낮추거나 [0, 1] 검증을 넣는다. |
| 14 | Info | `src/swing_it/news/judge.py:415-424` | 상태 파일 잠금이 없다. 같은 런을 두 프로세스가 동시에 돌리면 같은 청크를 이중 제출할 수 있다. | `<run>.lock` 배타 잠금(`O_EXCL`)을 둔다. |
| 15 | Info | `src/swing_it/news/judge.py:129-136` | `invalid_request_error` 는 계정 거절과 요청 자체의 오류를 구분하지 못한다. 후자인 쌍은 시도로 세지지 않아 매 새 표본마다 다시 뽑힌다(과금 없음, 소음만 생긴다). | `error.message` 로 크레딧 부족만 골라 비시도로 처리하거나, 반복 횟수를 따로 센다. |

## 7. 테스트 커버리지
`tests/test_news_judge.py`(951줄)는 `httpx.MockTransport` 위의 `FakeAPI`(146~222)로 배치 생성·조회·결과·목록을 흉내 낸다. 덮는 것은 다음과 같다.
- 요청 모양
  - 운영 프롬프트·한도: `test_build_request_uses_live_prompt_and_limits` (68).
  - Haiku 5.5 전용: `test_only_haiku55_builds_requests` (94), `test_cli_rejects_haiku45_before_reading_anything` (105).
  - temperature 없음·thinking disabled·보충: `test_haiku55_request_has_no_temperature_thinking_disabled_and_addendum` (776).
  - 평문 system 해시: `test_input_hash_is_over_the_plain_system_so_old_cache_rows_stay_valid` (787).
- 표본·비용
  - 층화 표본: `test_stratified_sample_is_proportional_seeded_and_covers_strata` (111).
  - 추정 비용: `test_estimate_cost_*` (121, 131).
  - 실측 비용: `test_usage_cost_uses_batch_prices_and_cache_multipliers` (835), `test_collect_records_billed_usage_per_result_in_state_and_summary` (807).
- 실행 흐름
  - 예산 중단: `test_budget_abort_submits_nothing` (240), `test_resume_aborts_when_remaining_chunks_exceed_current_budget` (452).
  - 제출·수집·캐시 건너뛰기: `test_run_submits_polls_and_writes_cache_skipping_cached` (249).
  - 오류 분류: `test_results_errored_and_schema_failures_go_to_errors_file` (268), `test_credit_and_auth_errors_do_not_burn_an_attempt` (298), `test_failure_counts_dedupe_by_key_and_batch` (364).
  - 웨이브·재개: `test_max_submit_caps_the_wave_and_leaves_the_run_resumable` (343), `test_crash_after_first_chunk_rerun_submits_only_the_rest_of_the_same_sample` (385), `test_completed_run_refuses_fresh_sample_without_new_run` (413), `test_resume_sends_the_stored_runs_addendum_not_todays_flag` (842).
  - dry-run 은 HTTP 를 쓰지 않는다: `test_dry_run_makes_no_http_calls` (426), `test_dry_run_calibrate_counts_tokens_but_never_creates_a_batch` (575), `test_cli_dry_run_passes_the_api_key_only_when_calibrating` (604).
- 캐시 검증: `test_cache_rows_store_the_input_hash_of_what_was_judged` (473), `test_changed_input_is_rejudged` (482), `test_legacy_rows_without_hash_valid_only_if_input_unchanged` (495), `test_cache_row_valid_rejects_an_empty_row` (745).
- create 안전성
  - 5xx 비재시도: `test_create_5xx_is_not_retried_and_fails_loudly` (528).
  - 미기록 배치가 있으면 재실행 거부 + adopt: `test_rerun_after_uncertain_create_refuses_when_an_unknown_batch_exists` (539).
  - 미생성이면 재제출: (557).
  - 4xx 비재시도: (567).
  - 429 재시도·포기: (636, 653), `retry_after_seconds` (667).
- 수집 전용: `test_collect_only_*` (688, 703).
- 날짜 선택: `test_select_days_*` (726~741).
- prefilter: `test_prefilter_is_off_by_default_and_a_parameter` (857).
- 원장 순서
  - 정확 시각·usage 기록: `test_collect_writes_the_ledger_with_exact_result_time_and_usage` (899).
  - 원장 실패 시 파일 불변·미처리 유지: `test_ledger_failure_leaves_files_untouched_and_the_batch_unprocessed` (928).
- 파일 이름: `test_run_files_are_named_after_the_run` (945).

`tests/test_news_judgments_db.py:57-60`: `judge_spec` 가 등록된 judge(`V2R3_HAIKU55`, `V2_HAIKU55`)로 풀리고 Haiku 4.5 를 거절하는지 본다.

덮지 않는 경로:
- `submit` 의 `httpx.TransportError` 분기(522~526). 테스트는 HTTP 상태 코드로만 실패를 흉내 낸다(`CreateFails`, 509~525).
- `_http` 재시도 루프(429/5xx 백오프)와 TransportError 미처리(§6 #2).
- `expired`·`canceled` 결과 처리(§6 #4), `missing_result` 대량 발생 시나리오.
- `adopt_batch` 의 잘못된 배치 채택(§6 #3), 같은 크기 불확실 create 가 여럿일 때의 거부 분기(657~660).
- 재개 런과 원장 judge 불일치(§6 #1).
- `_candidates` 의 `created_at` 창 제외, `limit` 페이지 경계.
- `main` 의 `--collect-only --dry-run` 조합, cwd 가 레포 루트가 아닌 실행(§6 #6), `.env` 폴백(`_api_key`).
- `stratified_sample` 의 `n<0`, `estimate_cost` 의 `cache_hit_rate` 범위 밖.
