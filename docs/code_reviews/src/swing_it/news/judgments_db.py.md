# `src/swing_it/news/judgments_db.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 324줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

기사 LLM 판정 **원장**(quant-airflow DB 의 `judges`·`article_judgments`, migration 016)을 읽고 쓰는 창구다. docstring(`judgments_db.py:1-20`)의 규칙:

- **판정의 정본은 DB 다.** `data/eval/judge_runs/` 의 JSONL·상태 파일은 재개·재시도용 작업 상태일 뿐이다(`:3`).
- judge 이름 하나 = 모델·system 프롬프트·user 템플릿·파라미터 한 벌. 한 글자라도 다르면 새 이름이어야 하고, 같은 이름이 다른 정의로 있으면 `JudgeCollision` (`:7-8`).
- (기사, 종목, judge) 당 한 행. **성공 행은 덮어쓰지 않는다** — 실패 행(output NULL)만 나중 성공이 바꾼다(`:9-10`).
- 각 레포는 자기 소유(`owner_repo`) judge 의 행만 쓴다. 옛 파일의 일회성 이전만 예외(`:11-13`). `v2-haiku45` 는 2026-10-12 quant-airflow migration 018 이 `legacy` 스키마로 보관했다.
- 쌍 키 `uuid|code` 의 uuid 는 `pair_key_article(news_articles.id)` (uuid5)라 역산이 불가능 → `key_map` 이 `news_company_feed` 의 기사 id 전부로 역사전을 만들고, 못 푸는 키는 추측하지 않고 센다(`:15-17`).
- DSN 은 `load_env_db`/`KR_QUANT_DB` 로만 읽고 찍지 않는다(`:19`).

이 모듈은 이 레포에서 **DB 에 쓰기를 하는 몇 안 되는 경로**다(CLAUDE.md 는 `kr_quant` 를 읽기 전용으로 규정하지만, 판정 원장은 swing-it 소유 judge 의 행을 쓰도록 016 이 설계됨 — docstring `:11` 근거).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `OWNER` | 상수 | `"swing-it"` | — | 39 |
| `JudgeCollision` | 예외 클래스 | `RuntimeError` 하위 | — | 42-43 |
| `JudgeSpec` | frozen dataclass | `judge, model, system_prompt, user_template: str, params: dict, output_schema, owner_repo, description: str`; `system_sha256 → str`(property); `identity() → tuple` | — | 46-63 |
| `ARCHIVED_JUDGES` | 상수 | `frozenset({"v2-haiku45"})` | — | 75 |
| `V2R3_HAIKU55` | 상수(JudgeSpec) | `v2r3-haiku55`: `_SYSTEM + "\n\n" + ADDENDUM_R3.strip()`, Haiku 5.5, `{"max_tokens": 400, "thinking": disabled}` | — | 78-92 |
| `V2_HAIKU55` | 상수(JudgeSpec) | `v2-haiku55`: `_SYSTEM` 그대로 | — | 95-108 |
| `KNOWN_JUDGES` | 상수 | `{name: JudgeSpec}` (위 두 개) | — | 110 |
| `spec_for_request` | 함수 | `(model: str, system: str, params: dict) → JudgeSpec` | `JudgeCollision`(일치 없음) | 113-122 |
| `register_judge` | 함수(DB) | `(con, spec: JudgeSpec) → bool` (새로 등록 True) | `JudgeCollision`(보관됨·정의 다름), DB 예외 | 128-153 |
| `dedupe_rows` | 함수 | `(rows: Iterable[dict]) → list[dict]` | `KeyError` | 170-181 |
| `write_judgments` | 함수(DB) | `(con, rows: Iterable[dict], page_size: int=2000) → dict[str, int]` (`inserted/updated/unchanged`) | `ValueError`(output/error 둘 다 또는 둘 다 없음), DB 예외(롤백 후 재발생), `ImportError`(psycopg2 없음) | 184-214 |
| `key_map` | 함수(DB) | `(con) → dict[str, str]` (uuid → article_id) | DB 예외 | 217-221 |
| `resolve_keys` | 함수 | `(keys: Iterable[str], kmap: dict[str, str]) → (dict[str, tuple[str, str]], list[str])` | — | 224-235 |
| `read_judgments` | 함수(DB) | `(con, judge: str, keys: Iterable[str]\|None=None, *, include_errors: bool=False) → dict[str, dict]` | DB 예외 | 238-258 |
| `judgment_row` | 함수 | `(article_id, code, judge, input_hash, *, output=None, error=None, judged_at: datetime, judged_at_exact: bool, batch_id=None, usage=None) → dict` | `ValueError`(토큰 값 int 변환 실패) | 261-276 |
| `connect_db` | 함수(DB) | `() → connection` | `RuntimeError`(Postgres DSN 아님) | 279-286 |
| `UnmappedKeys` | 예외 클래스 | `RuntimeError` 하위 | — | 289-290 |
| `JudgmentLedger` | 클래스 | `(con, spec: JudgeSpec, kmap: dict\|None=None)`; `record(entries: list[dict]) → dict[str, int]` | `PermissionError`(타 레포 소유), `UnmappedKeys`, `JudgeCollision`, DB 예외 | 293-324 |

비공개 헬퍼:
- `_canon(params)` (`:66-67`) — `json.dumps(sort_keys, ensure_ascii=False, separators=(",", ":"))` 정규형.
- `_COLS` (`:156-157`) — `article_judgments` 쓰기 열 13개.
- `_UPSERT` (`:159-167`) — `INSERT … ON CONFLICT (article_id, code, judge) DO UPDATE … WHERE … RETURNING (xmax = 0)`.
- `JudgmentLedger.record` 안의 지연 `key_map` 캐시(`_kmap`), 첫 기록 때 1회 등록(`_registered`).

## 3. 데이터 흐름

**입력**
- 판정기(`judge.py`)가 배치 결과마다 만든 entries: `{"key": "uuid|code", "input_hash", "output": dict|None, "error": str|None, "batch_id", "judged_at": aware datetime, "judged_at_exact": True, "usage": API usage dict}` (`judge.py:701-707`).
- `import_legacy` 가 `judgment_row` 로 만든 행(이전 경로).
- DB: `news_company_feed.article_id`(역사전), `judges`(model, system_sha256, user_template, params jsonb), `article_judgments`.
- 프롬프트 상수: `prompt._SYSTEM`, `_USER_TEMPLATE`, `_MAX_OUTPUT_TOKENS`, `ADDENDUM_R3`, `system_with_addendum`.

**처리**
1. `JudgmentLedger.record` (`:307-324`): entries 가 비면 0 반환 → `key_map` 1회 로드(약 142만 기사, `:218`) → `resolve_keys` 로 전부 풀리는지 확인, 하나라도 못 풀면 `UnmappedKeys`(쓰기 전, 등록 전) → `register_judge` 1회 → `judgment_row` 로 행 변환 → `write_judgments`.
2. `register_judge` (`:128-153`): 보관 이름 거절 → `SELECT model, system_sha256, user_template, params` → 있으면 identity 비교(같으면 False, 다르면 `JudgeCollision`) → 없으면 INSERT 후 commit.
3. `write_judgments` (`:184-214`): `dedupe_rows`(같은 PK 는 성공 우선, 같은 종류면 나중) → output/error 배타 검증 → 2,000행씩 `execute_values(_UPSERT, fetch=True)` → `RETURNING (xmax=0)` 로 insert/update 구분, 반환 안 된 행은 unchanged → 전부 끝나면 commit, 예외면 rollback 후 재발생.
4. `_UPSERT` 의 갱신 조건(`:164-165`): 기존 행이 실패(`output IS NULL`)이고, (새 행이 성공) 또는 (새 실패의 `judged_at` 이 더 늦음)일 때만. 그 외는 그대로.
5. `read_judgments` (`:238-258`): judge 의 행 전부(기본 성공만)를 읽어 `pair_key_article(article_id)|code` 키로 다시 만들고 `keys` 가 주어지면 Python 에서 거른다.

**출력**
- `write_judgments`/`record`: `{"inserted", "updated", "unchanged"}`. 부수효과: `judges`·`article_judgments` INSERT/UPDATE, commit.
- `read_judgments`: `{"uuid|code": {"article_id", "code", "input_hash", "output": dict|None, "error", "judged_at", "judged_at_exact", "batch_id"}}`.
- `key_map`: `{uuid5 문자열: "toss:xxxxxxxxxxxx"}`.

```
judge.py batch result ─> entries[{key,input_hash,output|error,usage,...}]
        │
JudgmentLedger.record
   ├─ key_map(news_company_feed.article_id ~1.42M) ─> resolve_keys ──(missing)──> UnmappedKeys (no write)
   ├─ register_judge(judges: identity check / INSERT+commit)
   └─ judgment_row ─> write_judgments ─dedupe─> execute_values(_UPSERT, 2000/page) ─commit/rollback
                                                 └─> article_judgments (success never overwritten)
read_judgments(judge) ─> {uuid5(article_id)|code: row}  ─> research/experiments/news_persistence_swing.py
```

## 4. 의존 관계

- import: 표준 `datetime, hashlib, json, collections.abc.Iterable, dataclasses`. 지연 import: `psycopg2.extras.Json, execute_values` (`:190`), `swing_it.storage.connect, load_env_db` (`:281`).
  내부: `swing_it.news.prompt` (`_MAX_OUTPUT_TOKENS, _SYSTEM, _USER_TEMPLATE, ADDENDUM_R3, system_with_addendum`, `:30-36` — 비공개 이름 세 개), `swing_it.news.sweep.pair_key_article` (`:37`).
- 이 파일을 쓰는 곳(grep `news.judgments_db`):
  - `src/swing_it/news/judge.py:72` — `JudgmentLedger, connect_db, spec_for_request`; 사용 `judge.py:213`(`spec_for_request`), `:392`, `:759`(`ledger.record`), `:1115`(`JudgmentLedger(connect_db(), spec)`).
  - `src/swing_it/news/import_legacy.py:41-50` — `KNOWN_JUDGES, JudgeSpec, connect_db, judgment_row, key_map, register_judge, resolve_keys, write_judgments`.
  - `research/experiments/news_persistence_swing.py:40` — `read_judgments` (`:65` 에서 성공 행의 output 만).
  - `tests/test_news_judgments_db.py:18`, `tests/test_news_import_legacy.py:13`, `tests/test_news_judge.py:872`.
  - 총 6곳(코드 3, 테스트 3).

## 5. 함수별 심층 리뷰

### `JudgeSpec` / `identity` / `_canon` (`judgments_db.py:46-67`)
- `params` 는 `field(hash=False)` — dict 라 해시 불가이므로 해시에서 뺐다. frozen 이지만 dict 자체는 변경 가능하다(생성 후 변경하는 코드는 없음).
- `identity()` 는 (model, system sha256, user_template 원문, params 정규형). **`output_schema` 는 identity 에 없다** — 같은 이름에 스키마만 다른 정의는 충돌로 잡히지 않는다(정보; 스키마는 프롬프트가 정하므로 실제로는 system 해시에 반영된다).
- `_canon` 은 키 정렬·공백 없는 JSON. DB 의 jsonb 를 dict 로 되읽어 같은 함수로 정규화하므로 비교가 안정적이다(jsonb 가 정수/실수 표현을 바꾸지 않는 한).

### 상수 judge (`judgments_db.py:70-110`)
- `V2R3_HAIKU55.system_prompt = system_with_addendum(_SYSTEM, ADDENDUM_R3.strip())` = `_SYSTEM + "\n\n" + r3`. 테스트가 바이트 고정(`tests/test_news_judgments_db.py:39-46`), r3 상수가 커밋된 사전등록 파일과 같다는 것도 확인(`:49-54`).
- description 은 "system 은 cache_control 블록으로 보내지만 모델 입력은 같다"(`:89`)고 적는다 — 해시는 평문 system 으로 계산.

### `spec_for_request` (`judgments_db.py:113-122`)
- user 템플릿은 항상 `_USER_TEMPLATE` 로 가정한다. 판정기가 다른 템플릿을 쓰면 identity 가 맞지 않아 `JudgeCollision` → 안전한 쪽.

### `register_judge` (`judgments_db.py:128-153`)
- 보관 이름은 DB 조회 전에 거절(`:133-134`).
- SELECT 후 INSERT 는 원자적이지 않다. 두 프로세스가 같은 judge 를 처음 동시에 등록하면 한쪽이 PK 위반으로 실패한다(재시도하면 SELECT 경로로 False). 판정기는 한 번에 하나 도는 운영이라 실해는 낮다.
- 등록은 자체 commit 이다. 뒤이은 `write_judgments` 가 실패해도 judge 행은 남는다(무해 — 같은 정의 재등록은 no-op).
- `params` 가 문자열로 오면 `json.loads` (`:142`) — 드라이버가 jsonb 를 dict 로 주지 않는 환경 대비.

### `_COLS` / `_UPSERT` (`judgments_db.py:156-167`)
- 갱신 대상 열은 `input_hash` 이후 전부(`_COLS[3:]`) — 실패 → 성공 전환 시 input_hash·batch_id·토큰까지 모두 성공 행 것으로 바뀐다.
- `RETURNING (xmax = 0) AS inserted` 는 PostgreSQL 내부 열을 쓰는 관용구다. INSERT 된 행은 xmax=0, UPDATE 된 행은 0 이 아니다. WHERE 가 거짓이라 아무 일도 없던 행은 RETURNING 에 나오지 않는다 → `unchanged`.
- 성공이 실패를 대체할 때 시각 비교를 하지 않는다 — 더 이른 성공도 더 늦은 실패를 바꾼다. 원장 규칙("실패 행만 나중 성공이 바꾼다")의 "나중"은 쓰기 순서 의미이며, 판정 결과로는 성공을 우선하는 의도로 읽힌다.
- 실패끼리는 `judged_at` 이 **엄격히** 큰 경우만 갱신 → 같은 행 재이전은 no-op(멱등, `:163` 주석).

### `dedupe_rows` (`judgments_db.py:170-181`)
- 이전 것이 성공이고 새것이 실패인 경우만 새것을 버린다. 실패끼리는 **반복 순서상 나중**이 이기고 `judged_at` 은 보지 않는다. 한 호출 안에서 늦은 실패가 앞에 오면 이른 실패가 남는다(그 뒤 DB 의 `judged_at >` 조건이 기존 행과만 비교). 판정기 경로는 한 배치 결과라 judged_at 이 같아 실해 없음.
- 한 `INSERT … ON CONFLICT` 가 같은 행을 두 번 건드리면 PG 가 오류를 내므로 필수 단계다(`:173`).

### `write_judgments` (`judgments_db.py:184-214`)
- 검증: output 과 error 가 **정확히 하나**만 None 이 아니어야 한다(`:193-195`). output 이 빈 dict `{}` 이면 None 이 아니므로 성공으로 친다.
- `Json(r["output"])` 으로 jsonb 바인딩, 다른 열은 그대로. `judged_at` 은 aware datetime 을 기대(타입 검사는 없음).
- 페이지 루프는 바깥에서 자르고 `execute_values` 의 `page_size` 도 같은 값이라 한 번의 문으로 나간다. `fetch=True` 는 psycopg2 2.8+ 필요.
- 예외 시 `rollback` 후 재발생 — 앞 페이지까지 포함해 전체가 되돌려진다(commit 은 마지막에 한 번). 판정기는 이 예외로 배치를 완료 처리하지 않는다(`judge.py:759` 주석).

### `key_map` (`judgments_db.py:217-221`)
- `SELECT DISTINCT article_id FROM news_company_feed` 전부를 읽고 uuid5 를 계산한다. docstring 기준 약 142만 → 문자열 쌍 142만 개(수백 MB 수준 메모리, 추정)와 uuid5 142만 번.
- 피드에 없는 기사(다른 출처 기사)의 판정은 풀 수 없다 — 이 판정 체계의 쌍은 전부 피드에서 나오므로 정상.

### `resolve_keys` (`judgments_db.py:224-235`)
- `partition("|")` — 코드가 빈 문자열이면 missing. uuid 가 사전에 없으면 missing. 추측 없음.

### `read_judgments` (`judgments_db.py:238-258`)
- judge 의 행 **전체**를 가져와 Python 에서 `keys` 로 거른다. 키 일부만 필요해도 전체 스캔 + 행마다 uuid5 계산. 정확성 문제는 아니다.
- 기본은 `output IS NOT NULL` 만. `include_errors=True` 면 실패 행도.
- output 이 문자열(드라이버가 jsonb 를 문자열로 줄 때)이면 `json.loads`.
- 같은 (article_id, code) 는 judge 안에서 PK 라 키 충돌이 없다.

### `judgment_row` (`judgments_db.py:261-276`)
- API usage 이름(`cache_creation_input_tokens`, `cache_read_input_tokens`)을 원장 열 이름으로 바꾼다. 없는 키는 None(0 이 아님).

### `connect_db` (`judgments_db.py:279-286`)
- `load_env_db()` 가 환경변수 또는 **CWD 의 `.env`** 에서 DSN 을 읽는다(`storage.py:38-49`). Postgres 접두가 아니면 `RuntimeError` — sqlite 폴백이 없다.
- 쓰기 연결이므로 `readonly` 를 걸지 않는다(의도). DSN 은 출력하지 않는다.

### `JudgmentLedger` (`judgments_db.py:293-324`)
- 생성 시 `owner_repo != "swing-it"` 이면 `PermissionError` — 타 레포 judge 쓰기 금지 규칙의 코드 강제.
- `record` 순서가 중요하다: 키 풀기 실패면 **등록조차 하지 않고** 예외(`tests/test_news_judgments_db.py:155-160`).
- `_kmap` 은 첫 `record` 때 한 번만 로드한다. 장시간 실행 중 피드에 새 기사가 들어오면 그 키는 `UnmappedKeys` 로 멈춘다(안전 쪽 실패). 판정 대상 쌍은 쌍 파일 생성 시점에 이미 피드에 있으므로 정상 흐름에선 걸리지 않는다.
- entries 의 `input_hash`·`judged_at`·`judged_at_exact` 는 필수 키(`e[...]`) — 누락 시 `KeyError`. 판정기는 해시 없는 행을 원장에 넘기지 않는다(`judge.py:702-704`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/news/judgments_db.py:136-152` | judge 등록이 SELECT→INSERT 로 비원자적이라 동시 첫 등록 시 PK 위반. | `INSERT … ON CONFLICT (judge) DO NOTHING` 후 재조회로 identity 비교. |
| 2 | Low | `src/swing_it/news/judgments_db.py:179` | 같은 PK 실패 행끼리는 `judged_at` 이 아니라 반복 순서로 고른다. | 실패끼리는 `judged_at` 큰 쪽을 남긴다(DB 규칙과 일치). |
| 3 | Info | `src/swing_it/news/judgments_db.py:61-63` | `identity()` 에 `output_schema` 가 없다 — 스키마 이름만 다른 같은 정의는 충돌로 안 잡힌다. | 의도라면 주석, 아니면 identity 에 포함. |
| 4 | Info | `src/swing_it/news/judgments_db.py:244-254` | `read_judgments(keys=...)` 가 judge 전체를 읽고 Python 에서 거른다(전체 스캔·행마다 uuid5). | 키가 적으면 `resolve_keys` 후 `(article_id, code) = ANY` 조회. |
| 5 | Info | `src/swing_it/news/judgments_db.py:220-221` | `key_map` 이 약 142만 행을 통째로 메모리에 올린다. | 필요한 키만 풀려면 쌍 파일의 기사 id 로 범위를 좁히는 경로 검토. |

## 7. 테스트 커버리지

`tests/test_news_judgments_db.py` (160줄, Fake 커서로 DB 없이):
- `test_judge_definitions_are_pinned` (`:39-46`): 두 judge 정의·params·sha256·모델, 보관 이름과 겹치지 않음.
- `test_r3_constant_is_the_committed_prereg_file` (`:49-54`): r3 상수 = 사전등록 파일 바이트.
- `test_judge_cli_definitions_resolve_to_the_registered_names` (`:57-65`): 판정기 정의 → judge 매핑, Haiku 4.5 거부, 다른 보충·params 는 `JudgeCollision`.
- `test_register_judge_inserts_once_and_rejects_a_changed_definition` (`:99-106`), `test_archived_judge_is_never_registered_again` (`:147-152`).
- `test_resolve_keys_never_guesses` (`:109-114`), `test_judgment_row_maps_api_usage_names` (`:123-125`), `test_dedupe_prefers_success_then_latest` (`:128-133`).
- `test_write_rejects_rows_with_both_or_neither` (`:136-139`, psycopg2 필요), `test_ledger_refuses_judges_owned_by_another_repo` (`:142-144`), `test_ledger_refuses_unmapped_keys_before_writing` (`:155-160`).

덮지 않는 경로: `_UPSERT` 의 실제 SQL 동작(성공 보존·실패 갱신 조건·`xmax` 집계 — 실 DB 필요), `write_judgments` 의 롤백, `read_judgments`, `key_map`, `connect_db`, 실패끼리의 dedupe 순서.
