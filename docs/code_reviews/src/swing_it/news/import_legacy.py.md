# `src/swing_it/news/import_legacy.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 259줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

판정 원장(`article_judgments`)이 생기기 전에 파일로만 남아 있던 **옛 배치 판정 캐시(JSONL)를 원장으로 한 번 옮기는** 도구다. 멱등 — 다시 돌려도 같다(`import_legacy.py:1`).

- `--judge` 는 `KNOWN_JUDGES`(Haiku 5.5 judge)만 받는다. 2026-10-09 이 도구로 옮긴 `v2-haiku45` 는 2026-10-12 quant-airflow migration 018 이
  `legacy` 스키마로 보관했고 그 경로는 지웠다(`:8-10`).
- 순서(하나라도 어긋나면 쓰지 않고 멈춘다, `:12-26`):
  1. **judge 정의 검증** — 캐시 행 무작위 표본(기본 2,000, 최소 1,000, 0=전부)의 `input_hash` 를 DB 기사(먼저 수집된 판) + 현재 종목 마스터 + judge 정의로
     재계산. 다르면 `--pairs`(판정 당시 쌍 파일)의 그 행 입력으로 재현되는지 본다 → 재현되면 "원천 차이"(DB 요약 판 차이·종목명 변경), 아니면 이전 거부.
  2. **키 풀기** — `uuid|code` → `news_articles.id`. 못 푸는 키는 세고 쓰지 않는다.
  3. **judged_at** — 그 쌍(같은 input_hash)을 담고 오류로 끝나지 않은 배치의 제출 시각, `judged_at_exact = FALSE`(Batch 결과 시각은 캐시에 없음, 제출 후 24시간 안).
     상태 파일에 없는 키는 캐시 파일 mtime(역시 FALSE).
  4. **오류 행** — 판정 시도였던 오류만(스키마 위반·과부하·결과 없음). 계정 거절(`invalid_request_error` 등)은 넣지 않고 센다. 성공이 있는 키의 오류는 넣지 않는다.
     같은 키의 오류가 여럿이면 마지막 배치.
- 원장 규칙상 성공 행은 덮어쓰지 않으므로 재실행은 새 행만 넣는다(`:28`).

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `MIN_VERIFY` | 상수 | `1000` | — | 57 |
| `load_jsonl` | 함수 | `(path: Path) → list[dict]` (없으면 `[]`) | `json.JSONDecodeError` | 65-68 |
| `batch_index` | 함수 | `(state_paths: list[Path]) → (dict[str, list[tuple[datetime, str, str\|None]]], dict[str, datetime])` | `KeyError`(batch 필드 누락), JSON 오류 | 71-84 |
| `attribute` | 함수 | `(key: str, input_hash: str, by_key: dict, errored: set[tuple[str, str]]) → tuple\|None` | `TypeError`(확인 필요 — 아래) | 87-90 |
| `load_articles_by_id` | 함수(DB) | `(con, ids: list[str]) → dict[str, tuple[str, str]]` | DB 예외 | 93-106 |
| `recompute_hash` | 함수 | `(spec: JudgeSpec, code: str, title: str, summary: str, stocks: dict) → str` | — | 109-114 |
| `pair_hash` | 함수 | `(spec: JudgeSpec, p: dict) → str` | `KeyError` | 117-121 |
| `scan_pairs` | 함수 | `(paths: list[Path], keys: set[str]) → dict[str, list[dict]]` | 파일·JSON 오류 | 124-136 |
| `verify` | 함수(DB) | `(con, spec, rows: list[dict], resolved: dict, n: int, seed: int=0, pairs: list[Path]\|None=None) → dict` | `KeyError`(행에 input_hash 없음) | 139-161 |
| `build_rows` | 함수 | `(spec, cache, errors, resolved, by_key, submitted, fallback_at: datetime, stats: Counter) → list[dict]` | `KeyError` | 164-209 |
| `main` | CLI | `(argv: list[str]\|None=None) → int` | `SystemExit`(REFUSED, argparse), DB 예외 | 212-255 |

비공개 헬퍼:
- `_ts(s)` (`:60-62`) — ISO 문자열(`Z` 허용) → aware datetime, naive 면 UTC.

## 3. 데이터 흐름

**입력**
- `--cache` JSONL: 판정기 캐시 행 `{"key": "uuid|code", "input_hash": str, "v2": {…추출 필드…, "score"}}` (`judge.py` 가 쓰는 형식).
- `--errors` JSONL: `{"key", "reason": "schema"|"errored"|"missing_result", "batch_id", "detail"}`.
- `--states` JSON: `{"batches": [{"id", "submitted_at", "custom_ids": {cid: key}, "input_hashes": {cid: hash}}], "history": [{"batches": [...]}]}`.
- `--pairs` JSONL(선택): 판정 당시 쌍 파일(`pairs.py` 출력 형식).
- DB: `news_company_feed`(키 역사전), `news_articles(id, title, summary, collected_at, published_at)`, `stocks`/`delisted_stocks`(`pairs.load_stocks`).

**처리**
1. 캐시·오류 로드(`:225-226`). 캐시에 같은 키가 두 번 이상이면 REFUSED(`:227-229`).
2. `connect_db` → `key_map` → 캐시·오류 키 전체를 `resolve_keys` (`:230-232`). 못 푼 수는 stats 에만.
3. `verify` (`:139-161`): 풀린 캐시 행에서 `Random(0)` 표본 n 개 → 기사 판 선택(`load_articles_by_id`, collected_at 가장 이른 판) →
   `recompute_hash`(body = summary 또는 title, category None, 종목 마스터 없으면 name=code) → 불일치 행은 `scan_pairs` 로 당시 쌍 행을 찾아 `pair_hash` 로 재현 확인.
4. 표본이 부족하거나 재현 안 된 행이 하나라도 있으면 REFUSED(`:240-242`).
5. `batch_index` 로 키별 (제출 시각, batch id, input_hash) 목록과 batch → 제출 시각(`:244`). 캐시 파일 mtime 을 폴백 시각으로(`:245`).
6. `build_rows` (`:164-209`):
   - 성공: `attribute` 로 같은 input_hash(또는 해시 미기록 None)이고 그 키가 오류로 끝나지 않은 배치 중 **가장 이른** 것 → judged_at/batch_id, 없으면 mtime·batch None.
   - 오류: 판정 시도가 아니면(`judge.counts_as_attempt`) 건너뜀 → 성공이 있으면 건너뜀 → 키 못 풀면 건너뜀 → 제출 시각이 가장 늦은(같으면 나중 줄) 오류 하나 →
     그 배치의 input_hash 가 상태 파일에 없으면 건너뜀 → `error = "<reason>: <detail>"`.
7. `--dry-run` 이면 집계만 출력. 아니면 `register_judge` → `write_judgments` (`:251-252`).

**출력**
- DB 쓰기: `judges`(없으면 등록), `article_judgments` upsert(성공 보존, `judgments_db._UPSERT`). 모든 행 `judged_at_exact = False`.
- stdout JSON: judge, verify 요약, stats(`cache_rows, error_rows, unmapped_keys, unmapped_ok_rows, ok_judged_at_batch|mtime, error_*`), `inserted/updated/unchanged`, `unmapped_examples`.

```
--cache ─┐            --errors ─┐          --states ─> batch_index ─> by_key, submitted
         v                      v
  dup key? ─REFUSE      key_map(news_company_feed) ─> resolve_keys
         │
  verify: sample n ─> news_articles(earliest) + stocks ─> recompute_hash == input_hash ?
                      └ mismatch ─> scan_pairs(--pairs) ─> pair_hash == ? (source diff) / else REFUSE
         │
  build_rows: success ─attribute─> (judged_at, batch_id) | mtime
              errors ─counts_as_attempt / superseded / latest batch / input_hash from state─> error rows
         │
  --dry-run ? print : register_judge + write_judgments ─> article_judgments
```

## 4. 의존 관계

- import: 표준 `argparse, datetime, json, random, sys, collections.Counter, pathlib.Path`.
  내부: `swing_it.news.judgments_db` (`KNOWN_JUDGES, JudgeSpec, connect_db, judgment_row, key_map, register_judge, resolve_keys, write_judgments`, `:41-50`),
  `swing_it.news.pairs.load_stocks` (`:51`), `swing_it.news.prompt.build_prompt, judgment_input_hash` (`:52`), `swing_it.news.judge.counts_as_attempt` (`:55` —
  판정기 모듈 전체를 import 하므로 httpx 등 판정기 의존성이 따라 들어온다; 주석은 순환이 없다고 적는다).
- 이 파일을 쓰는 곳(grep `news.import_legacy`):
  - `tests/test_news_import_legacy.py:12` — `attribute, batch_index, build_rows, main, pair_hash`.
  - 문서 언급: 없음(다른 코드 호출자 없음). 진입점은 `python -m swing_it.news.import_legacy`. 총 1곳.

## 5. 함수별 심층 리뷰

### `_ts` (`import_legacy.py:60-62`)
- `Z` → `+00:00` 치환 뒤 `fromisoformat`. naive 는 UTC 로 간주.

### `load_jsonl` (`import_legacy.py:65-68`)
- 경로가 없거나 파일이 없으면 빈 리스트 — `--cache` 경로 오타가 "캐시 0행"으로 조용히 통과한다. 그 경우 verify 표본 0 → `v["sample"] < min(1000, 0)` 거짓 → 0행 쓰기로 정상 종료한다. (`main` 은 이후 `args.cache.stat()` (`:245`)에서 `FileNotFoundError` 로 멈춘다 — 그래서 실제로는 쓰기 전에 실패한다.)

### `batch_index` (`import_legacy.py:71-84`)
- 현재 `batches` 와 `history[].batches` 를 모두 모은다. 같은 batch 가 두 곳에 있으면 키별 목록에 중복 튜플이 생긴다(동일 튜플이라 정렬·선택에 무해).
- `input_hashes` 가 없는 옛 상태면 해시 None.

### `attribute` (`import_legacy.py:87-90`)
- 후보 = 해시가 같거나 None, `(key, batch_id)` 가 오류 집합에 없음. `sorted` 로 (제출 시각, batch id, 해시) 오름차순 첫 번째 = 가장 이른 배치.
- `errored` 는 계정 거절 오류까지 포함한다 — 그 배치에선 성공이 나올 수 없으니 맞다.
- `sorted` 가 튜플을 비교하므로 (시각, id) 가 같고 해시가 한쪽 None·한쪽 str 인 두 튜플이 있으면 `None < str` 비교로 `TypeError` 가 난다. 같은 batch 가 해시 유무만 다르게 두 번 기록된 상태 파일에서만 생긴다(확인 필요 — 실제 상태 파일에 그런 경우가 있는지).
- 해시 None 후보를 받아들이므로 해시가 기록되지 않은 배치가 다른 입력으로 판정했어도 그 배치로 귀속될 수 있다(시각만 영향, `exact=False` 로 표시됨).

### `load_articles_by_id` (`import_legacy.py:93-106`)
- `pairs.load_articles` 와 같은 판 선택 규칙(`(collected_at 또는 published_at, published_at)` 최소). 단 published_at 창 제한이 없어 id 의 모든 판을 본다 — 이쪽이 "먼저 본 판" 규칙에 더 충실하다. 두 함수가 서로 다른 판을 고를 수 있는 경우(첫 판이 ±7일 밖)는 verify 의 "원천 차이"로 드러난다.

### `recompute_hash` / `pair_hash` (`import_legacy.py:109-121`)
- `recompute_hash` 는 쌍 생성기 규칙(body = 요약 또는 제목, category None)을 그대로 따르고, 종목 마스터에 없으면 name 을 코드로 둔다(쌍 생성기는 그런 쌍을 아예 만들지 않음 — 그런 행은 불일치로 떨어져 `--pairs` 로 설명돼야 한다).
- `pair_hash` 는 당시 쌍 행의 body 를 그대로 쓴다(`p.get("body") or ""`). 판정기가 쓴 것과 같은 결합인지는 `tests/test_news_import_legacy.py:75-80` 가 확인.

### `scan_pairs` (`import_legacy.py:124-136`)
- 빠른 사전 필터 `line[9:45]` 는 줄이 `{"key": "<uuid 36자>` 로 시작한다고 가정한다(`pairs.py` 의 `json.dumps` 기본 구분자 출력과 일치). 다른 구분자·키 순서의 파일은 전부 놓치고 → 불일치가 "재현 안 됨"으로 남아 → 이전 거부(안전 쪽 실패).
- 같은 키가 여러 파일에 있으면 모두 모아 하나라도 재현하면 설명된 것으로 본다.

### `verify` (`import_legacy.py:139-161`)
- 표본은 `Random(seed=0)` 고정 — 재실행해도 같은 표본. `n >= len(pool)` 이면 전부.
- **성공 캐시 행만** 검증한다. 오류 행의 input_hash(상태 파일에서 가져옴)는 검증하지 않는다.
- DB 에 기사가 없으면 `("", "")` 로 해시를 계산해 불일치 → `--pairs` 없이는 거부.
- 캐시 행에 `input_hash` 가 없으면 `KeyError` (`:150`). 판정기는 해시 이전 캐시 행에 `input_hash` 를 넣지 않는다(`src/swing_it/news/judge.py:747-749` 주석 "entries from before hashing have none") — 그런 캐시는 이 도구로 못 옮기고 예외로 멈춘다(안전 쪽, 메시지는 불친절).

### `build_rows` (`import_legacy.py:164-209`)
- 성공 행: `output=r["v2"]` — 캐시 형식이 `v2` 키를 가진다고 가정. `input_hash` 필수(`:173,181`).
- 오류 선택 비교(`:196`): `(at or fallback_at) >= (prev 의 at or fallback_at)` — 제출 시각이 없는 오류는 mtime 으로 비교된다. 같으면 나중 줄이 이긴다.
- **통계 순서 문제**: `error_judged_at_batch|mtime` 을 증가시킨 **뒤에** input_hash 없음을 확인해 건너뛴다(`:201-205`). 건너뛴 행도 `error_judged_at_*` 에 잡혀 집계가 실제 쓴 행보다 크다.
- 오류 detail 이 dict 면 JSON 직렬화, 문자열이면 그대로 — `"<reason>: <detail>"`.

### `main` (`import_legacy.py:212-255`)
- `--sample` 이 1~999 면 1,000 으로 올린다(`:236`). 0 이하면 전부.
- 거부 조건(`:240`): 표본이 `min(1000, 풀린 캐시 행 수)` 미만이거나 재현 안 된 행 존재. 표본 계산상 첫 조건은 사실상 성립하지 않는다(방어 코드).
- 못 푼 캐시 행은 쓰지 않고 stats 에만(`unmapped_ok_rows`). 거부하지 않는다 — docstring 규칙("세어 보고하고 쓰지 않는다")과 일치.
- 폴백 시각은 캐시 파일 mtime — 파일 복사·touch 로 바뀐다. 성공 행엔 재실행 영향이 없고(덮어쓰기 금지), 오류 행은 더 늦은 mtime 이면 `judged_at` 이 갱신될 수 있다.
- 쓰기 전 `register_judge` 가 별도 commit. 쓰기 실패 시 judge 행만 남는다(무해).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/news/import_legacy.py:201-205` | `error_judged_at_batch/mtime` 통계를 input_hash 없음으로 건너뛰기 전에 올려 실제 쓴 오류 행보다 크게 보고한다. | 건너뜀 확인 뒤에 증가. |
| 2 | Low | `src/swing_it/news/import_legacy.py:150,173,181` | 캐시 행에 `input_hash` 가 없으면(해시 도입 전 판정기 캐시) `KeyError` 로 멈춘다. 안전 쪽이지만 원인이 메시지에 안 드러난다. | 해시 없는 행 수를 세어 REFUSED 메시지로 명시. |
| 3 | Low | `src/swing_it/news/import_legacy.py:89` | `sorted` 튜플 비교에서 (시각, batch id) 가 같고 해시가 None/str 로 갈리면 `TypeError`(확인 필요). | 정렬 키를 `(at, batch_id)` 로 한정. |
| 4 | Info | `src/swing_it/news/import_legacy.py:139-161` | verify 는 성공 행만 검사하고 오류 행의 input_hash 는 검사하지 않는다. | 오류 행은 출력이 없어 영향이 작다 — docstring 에 범위 명시. |
| 5 | Info | `src/swing_it/news/import_legacy.py:131` | `scan_pairs` 사전 필터가 `{"key": "` 접두 고정 형식에 의존(다른 형식이면 모두 놓쳐 거부). | 실패 시 "쌍 파일에서 키를 하나도 못 찾음"을 따로 보고. |
| 6 | Info | `src/swing_it/news/import_legacy.py:55` | `counts_as_attempt` 하나 때문에 판정기 모듈 전체를 import 한다. | 공용 상수·함수를 작은 모듈로 분리 검토. |

## 7. 테스트 커버리지

`tests/test_news_import_legacy.py` (86줄, DB 없이):
- `test_success_is_attributed_to_the_batch_where_it_did_not_error` (`:44-51`): `batch_index` 가 history 포함, 오류 배치 제외 시 다음 배치, 둘 다 가능하면 가장 이른 배치, 해시 불일치·미지 키는 None.
- `test_build_rows_rules` (`:54-72`): 성공 귀속·mtime 폴백, 계정 거절 오류 건너뜀, 성공 있는 키의 오류 제외, 같은 오류 두 줄 → 한 행, `judged_at_exact` False, 통계 일부.
- `test_pair_hash_is_the_judge_definition_over_the_pair_as_judged` (`:75-80`): `pair_hash` = judge 정의 + 당시 쌍 입력.
- `test_archived_haiku45_judge_is_not_importable` (`:83-86`): argparse 가 보관 judge 이름을 거부.

덮지 않는 경로: `verify`·`load_articles_by_id`·`scan_pairs`(DB·파일 필요), `main` 의 REFUSED 분기(중복 키, 재현 실패), dry-run 출력, 오류 행 input_hash 없음 건너뜀과 그 통계, 서로 다른 배치 오류 중 최신 선택.
