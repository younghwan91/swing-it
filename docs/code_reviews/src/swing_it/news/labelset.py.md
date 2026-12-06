# `src/swing_it/news/labelset.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 377줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

스윙 2호(LLM 지속성) 판정 **프롬프트를 고르는 단계**의 도구다. v2 추출 필드(`subject, persistence, sentiment_direction, freshness, reports_price_move`)에
대해 **의미 정답지**(교사 라벨)를 만들고, Haiku 5.5 프롬프트 변형과 키워드 규칙 기준선을 그 정답지로 채점한다.

- docstring(`labelset.py:1-20`): 정답은 주가가 아니라 **기사 의미**다. 상위 모델(Opus 5.5, 채점표 + 생각)이 기사 내용만 보고 매긴다.
  "수익 데이터는 이 파일 어디에도 없다"(`:4`). 실제로 가격·수익 입력은 없다.
- 세 하위 명령: `sample`(400쌍 층화 표본, train/val/test), `teacher`(Opus 5.5 라벨), `eval`(Haiku 5.5 변형 또는 `rules` 채점).
  절차 규율: train 으로 고르고 val 은 마지막 한 번, test 는 한 번만(`:11`).
- 출처: daytrade-it `scripts/eval/persistence_labelset.py` @ ba0662a. 2026-10-08 실행 결과 사본이 `data/eval/persistence_swing/labelset/` 에 있고
  사전등록 수정 1 의 표가 그 숫자다(`:16-17`). 표본은 이미 뽑혀 있어 `sample` 을 다시 돌릴 일은 없다(`:19`).
- 패키지 개요(`src/swing_it/news/__init__.py:10`): "의미 정답지(교사 라벨)와 프롬프트 변형 채점".

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `API` | 상수 | `"https://api.anthropic.com/v1/messages"` | — | 43 |
| `D` | 상수 | `Path("data/eval/persistence_swing")` (CWD 상대) | — | 44 |
| `PAIRS` | 상수 | `~/git/daytrade-it/data/eval/universe_pairs_n300_prefiltered.jsonl` | — | 47 |
| `CACHE45_ARCHIVE` | 상수 | `~/git/daytrade-it/data/legacy/haiku45-judgments-2026-10-12.tar.gz` | — | 50 |
| `LABELSET`, `SAMPLE`, `TEACHER`, `RUNS` | 상수 | `D/labelset`, `…/sample.jsonl`, `…/teacher.jsonl`, `…/runs` | — | 51-55 |
| `FIELDS` | 상수 | 5개 필드 이름 튜플 | — | 56 |
| `cmd_sample` | 함수(CLI) | `(args) → None` | `SystemExit`(cache45 없음), `ValueError`(표본 부족), `FileNotFoundError` | 86-109 |
| `cmd_teacher` | 함수(CLI) | `(args) → None` | `SystemExit`(API 키 없음), `httpx.HTTPError`(재시도 소진) | 148-160 |
| `V3_EXTRA` | 상수 | v3 변형 system 보충 문자열 | — | 165-172 |
| `rules_label` | 함수 | `(p: dict) → dict[str, …]` (5필드) | `KeyError`(title 없음) | 192-214 |
| `PROMPTS` | 상수 | `D / "prompts"` — `vN.txt` 보충 파일 위치 | — | 217-219 |
| `haiku_request` | 함수 | `(p: dict, variant: str) → dict` (Messages API 요청 본문) | `FileNotFoundError`(변형 파일 없음) | 222-242 |
| `cmd_eval` | 함수(CLI) | `(args) → None` | `FileNotFoundError`(SAMPLE/TEACHER 없음), API 예외 | 254-280 |
| `is_event` | 함수 | `(v: dict) → bool` | `KeyError` | 283-290 |
| `report` | 함수 | `(keys, teacher, cand, sample, name, baseline45: bool=False) → dict` | `KeyError` | 293-352 |
| `main` | CLI | `() → None` | argparse `SystemExit` | 355-373 |

비공개 헬퍼:
- `_DT` (`:46`) — daytrade-it eval 데이터 디렉터리(홈 기준 절대 경로).
- `_key()` (`:58-62`) — `ANTHROPIC_API_KEY` 환경변수, 없으면 `sys.exit`.
- `_post(body)` (`:65-79`) — httpx 동기 POST, 429/5xx/529·JSON 파싱 실패 시 최대 4회(5·10·15초 대기).
- `_text(resp)` (`:82-83`) — 응답 content 의 text 블록만 이어 붙인다.
- `_teacher_one(p)` (`:112-145`) — 한 쌍의 Opus 5.5 교사 라벨.
- `_haiku_one(arg)` (`:245-251`) — 한 쌍의 Haiku 5.5 판정, 파싱 실패면 None.
- `_PRICE, _STRUCT, _MULTIQ, _POS, _NEG` (`:179-189`) — 규칙 기준선 정규식. `_re` (`:177`) — 파일 중간 import(원문 배치 유지).

## 3. 데이터 흐름

**입력**
- `sample`: `--pairs` JSONL(daytrade-it 운영 사전필터 쌍; 키 `key, day, code, name, market, sector, title, body, category …`)과
  `--cache45` JSONL(Haiku 4.5 판정 `{"key", "v2": {...}}`). 둘 다 이 레포 밖 데이터다.
- `teacher`/`eval`: `SAMPLE`(쌍 + `split` + `v45`), `TEACHER`(`{"key", "usage", "stop", "teacher"|"error"}`), `PROMPTS/<variant>.txt`.
- 네트워크: `ANTHROPIC_API_KEY` 로 Messages API 동기 호출.
- 프롬프트: `swing_it.news.prompt` 의 `_SYSTEM`, `RUBRIC`, `build_prompt`, `parse_features`.

**처리**
1. `cmd_sample` (`:86-109`): `day` 가 2026-03~09 인 쌍 중 4.5 판정이 있는 것 → 4.5 `subject == "main"` 260 + 나머지 140 을 `Random(seed=11)` 로 표본 →
   섞기 → 인덱스로 split(짝수 train 200, 홀수 중 `(i//2)%2==0` val 100, 나머지 test 100).
2. `cmd_teacher` (`:148-160`): SAMPLE 중 TEACHER 에 없는 키만 → 스레드 풀(기본 8)로 `_teacher_one` → 결과를 한 줄씩 append·flush.
   `_teacher_one` 은 system = `_SYSTEM + RUBRIC + rationale 지시`, `claude-opus-5-5`, `max_tokens 8000`, `output_config.effort=medium`.
   응답 text 의 첫 `{` ~ 마지막 `}` 를 JSON 으로 읽어 `rationale` 을 떼고 `parse_features` 로 스키마 검증.
3. `cmd_eval` (`:254-280`):
   - `rules`: `rules_label` 로 키워드 라벨 → `report` → `RUNS/summary.jsonl` append.
   - 그 외: `haiku_request` (`claude-haiku-5-5`, `max_tokens 400`, `thinking disabled`, v3 는 `V3_EXTRA`, 기타는 `PROMPTS/<variant>.txt` strip 후 `"\n\n"` 결합)
     → 기존 runs 파일에 없는 키만 호출 → `{"key", "v"}` append → `report` → summary append.
4. `report` (`:293-352`): 파싱된 키(`ok`)에 대해 필드별 정확도, 사건(`is_event`) P/R/F1, 교사 사건에서의 persistence 정확도,
   교사 `subject == main` 에서 persistence 3클래스 macro-F1. `baseline45` 면 표본 행의 `v45` 로 같은 열을 찍는다(반환값엔 미포함).

**출력**
- 파일(append): `SAMPLE`(덮어쓰기), `TEACHER`, `RUNS/<variant>_<split>_r<rep>.jsonl`, `RUNS/summary.jsonl`
  (`{"variant","split","rep","n","parsed","event_f1","pers_acc","pers_macro_main","acc_<field>"...}`).
- stdout 채점표. 네트워크 호출(유료).

```
--pairs + --cache45 ──cmd_sample(seed 11, 260 main + 140 rest)──> labelset/sample.jsonl (split, v45)
sample.jsonl ──_teacher_one(Opus 5.5, RUBRIC)──> labelset/teacher.jsonl  (append, resume by key)
sample.jsonl + teacher.jsonl ──┬─ rules_label ──────────────────────────┐
                               └─ haiku_request(variant) ─_post─> runs/<v>_<split>_r<rep>.jsonl
                                                                         v
                                                  report(acc, event F1, macro-F1) ─> runs/summary.jsonl
```

## 4. 의존 관계

- import: 표준 `argparse, json, os, random, sys, collections.Counter, concurrent.futures.ThreadPoolExecutor, pathlib.Path, re`(`_re`), `time`(함수 안);
  외부 `httpx`; 내부 `swing_it.news.prompt` (`_SYSTEM, RUBRIC, SchemaError, build_prompt, parse_features`, `:35-41`) — 비공개 이름 `_SYSTEM` 을 가져온다.
- 이 파일을 쓰는 곳(grep `news.labelset` / `import labelset`):
  - `tests/test_news_labelset.py` (모듈째 import, `haiku_request`, `is_event`, `rules_label`, `RUBRIC`, `report`, `PROMPTS` monkeypatch).
  - 문서 언급: `src/swing_it/news/__init__.py:10`. 운영 진입점은 `python -m swing_it.news.labelset`.
  - 다른 코드 호출자 없음(총 1곳).

## 5. 함수별 심층 리뷰

### `_key` / `_post` / `_text` (`labelset.py:58-83`)
- `_post` 는 **동기 Messages API** 호출이다. 429·500·502·503·529 와 `httpx.HTTPError`·`ValueError`(JSON 파싱 실패) 시 5·10·15초 간격으로 재시도, 네 번째 실패는 예외.
  `retry-after` 헤더는 보지 않는다(판정기 `judge.py` 의 `retry_after_seconds` 와 다름).
- 400·401·403·404 같은 다른 오류는 **예외 없이 오류 JSON 을 그대로 반환**한다. `_text` 는 `content` 가 없으니 `""` →
  교사는 `"error"` 행, Haiku 는 None 으로 기록된다(아래 재개 규칙과 결합해 영구 누락이 된다).
- 레포 CLAUDE.md "뉴스 LLM 판정" 절은 Batch API·system `cache_control`·create 재시도 금지를 의무로 적는다. 이 모듈은 400쌍 규모 평가 도구지만
  동기 루프·캐싱 없음·POST 재시도다. 규칙이 "판정기"를 대상으로 쓰였으므로 평가 도구에 그대로 적용되는지는 해석 문제다(확인 필요). 다만 5xx 후 재시도는
  서버가 이미 처리한 요청을 다시 과금할 수 있다.
- `time` 을 루프 안에서 import 한다(동작 무해).

### `cmd_sample` (`labelset.py:86-109`)
- `--cache45` 없으면 종료(`:88-90`). 4.5 판정 캐시는 2026-10-12 tar 로 보관됐다(`:48-50`).
- 문자열 비교 `"2026-03" <= p["day"][:7] <= "2026-09"` 로 월 필터.
- `rng.sample(main, 260)` 은 후보가 260 미만이면 `ValueError`.
- **디렉터리 생성 버그**: `D.mkdir(...)` (`:102`) 를 하고 `SAMPLE`(= `D/labelset/sample.jsonl`)을 연다(`:103`). `labelset/` 이 없으면 `FileNotFoundError`. 지금은 디렉터리가 이미 있어 드러나지 않는다.
- 같은 seed·같은 입력 순서면 같은 표본이다(입력 파일 줄 순서에 의존 — 문서 `:19` 의 "같은 표본이 나와야 한다" 전제).
- split 비율: train 200 / val 100 / test 100. 층(main/rest)이 split 에 균등 배분된다는 보장은 없다(섞은 뒤 인덱스 배정).

### `_teacher_one` (`labelset.py:112-145`)
- 교사 system 은 `_SYSTEM + "\n\n" + RUBRIC + rationale 지시`. body 는 `p.get("body") or ""` — 쌍 파일의 body(요약, 없으면 제목).
- `output_config: {"effort": "medium"}` 를 보낸다. thinking 설정은 명시하지 않는다(모델 기본). 응답에서 text 블록만 읽으므로 thinking 블록은 무시된다.
- JSON 추출은 첫 `{` ~ 마지막 `}`. rationale 안에 중괄호가 있어도 바깥 객체 하나면 문제없다.
- 오류는 `"error": "<예외명>: <text 앞 200자>"` 로 남는다. `KeyError` 도 잡는다.

### `cmd_teacher` (`labelset.py:148-160`)
- 재개: TEACHER 에 키가 있으면 건너뛴다(`:150`). **`error` 행도 "완료"로 친다** → 일시 오류(위 `_post` 의 비재시도 4xx 포함)로 실패한 쌍은 재실행해도 다시 시도되지 않는다.
  `cmd_eval` 은 `"teacher" in r` 인 행만 쓰므로(`:256`) 그 쌍은 채점 표본에서 조용히 빠진다.
- 비용 추정 `$4/M 입력, $20/M 출력` 하드코딩(`:159`). 캐시 토큰·thinking 토큰은 반영하지 않는다. 단가가 현행 Opus 5.5 가격과 같은지는 확인 필요.
- `ex.map` 은 입력 순서대로 결과를 내므로 앞쪽 요청이 느리면 뒤 결과 쓰기도 기다린다. 한 요청이 재시도 소진 예외를 내면 `ex.map` 반복에서 예외가 올라와 나머지 결과는 쓰이지 않는다(이미 쓴 줄은 flush 됨).

### `V3_EXTRA` / `PROMPTS` / `haiku_request` (`labelset.py:165-242`)
- `v2` = 운영 system 그대로, `v3` = `V3_EXTRA` 를 공백 없이 이어 붙임(문자열이 `"\n\n"` 으로 시작), 그 외 = `"\n\n" + <file>.strip()`.
  v3 결합 방식은 파일 변형과 다르지만 문자열 자체가 `\n\n` 으로 시작해 결과는 같은 모양이다.
- 요청은 `thinking: disabled`, temperature 없음 — CLAUDE.md 의 Haiku 5.5 규칙과 맞는다. system 은 평문 문자열이라 `cache_control` 이 없다(판정기 `judge.py` 는 `cache_system` 옵션으로 붙인다).
- `max_tokens 400` 은 `prompt._MAX_OUTPUT_TOKENS` 와 같은 값이지만 상수를 참조하지 않고 리터럴이다(드리프트 위험, 정보).
- `PROMPTS` 와 `D` 는 CWD 상대 경로다 — 레포 루트에서 돌려야 한다.

### `_haiku_one` (`labelset.py:245-251`)
- `parse_features(txt)` 실패(`SchemaError`, `ValueError`) → None. 네트워크 예외는 잡지 않아 `ex.map` 을 멈춘다.

### `cmd_eval` (`labelset.py:254-280`)
- 키 집합 = split 이 맞고 교사 라벨이 있는 키(`:257`). 교사 오류 쌍은 n 에서 빠지며 경고가 없다.
- 재개: runs 파일에 키가 있으면 건너뛴다(`:268-269`). **값이 None(파싱 실패·API 오류)인 행도 완료로 친다** → 일시 오류가 영구 None 이 된다.
- `rules` 변형은 `rep` 를 1 로 고정해 summary 에 append. 같은 split 을 여러 번 돌리면 summary 에 중복 행이 쌓인다(append 전용 의도).
- runs 파일은 `with` 종료 때 닫히며 줄 단위 flush 는 하지 않는다(중간 예외 시에도 컨텍스트 종료로 버퍼는 기록된다).

### `rules_label` (`labelset.py:192-214`)
- subject: 종목명이 제목 앞 `max(12, len(name)+6)` 자 안이면 main, 제목 어딘가면 partial, 아니면 mention. **`name` 이 빈 문자열이면** 첫 분기는 거짓이지만
  `"" in title` 이 참이라 `partial` 이 된다(`:199`).
- persistence: 제목+본문에 구조 키워드 → structural, 다분기 키워드 → multi_quarter, 아니면 one_off.
- sentiment: 제목에 주가 키워드가 있거나 긍·부정 키워드가 둘 다/둘 다 없으면 0. `_POS` 의 `인수` 와 `_STRUCT` 의 `인수` 가 겹쳐 M&A 기사는 자동으로 긍정이 된다.
- freshness: 제목에 `칼럼|사설|기고|인터뷰|전망|분석|해설` 이면 repeat. 채점표의 `follow_up` 은 만들지 않는다.
- 주석(`:176`)대로 "정답 보고 고치지 않는다" 규칙의 기준선이다.

### `is_event` (`labelset.py:283-290`)
- 사전등록 사건 정의: main · sentiment 1 · freshness ≠ repeat · 주가 보도 아님. `follow_up` 은 사건에 포함된다.

### `report` (`labelset.py:293-352`)
- **분모가 파싱 성공 키(`ok`)다.** 필드 정확도·사건 P/R/F1·macro-F1 모두 실패 쌍을 제외한 조건부 지표다. `parsed` 는 따로 찍고 반환하지만,
  변형 간 비교에서 파싱 실패율이 다르면 정확도가 과대평가된 쪽이 이긴다. 교사 사건 `te` 도 `ok` 안에서만 세므로 후보가 실패한 교사 사건은 재현율 분모에서도 빠진다.
- 0 나누기는 `max(1, …)`·`max(1e-9, …)` 로 막는다. 사건이 0개면 P=R=F1=0.
- macro-F1 은 교사 main 쌍의 3클래스, tp=0 이면 그 클래스 F1=0.
- `baseline45` 는 `ok` 의 모든 표본 행에 `v45` 가 있을 때만 켜진다. 4.5 사건 F1 공식은 `2|A∩B|/(|A|+|B|)` 로 위 F1 과 동치.

### `main` (`labelset.py:355-373`)
- `argv` 인자를 받지 않는다(테스트에서 CLI 를 직접 부르기 어렵다). 하위 명령 사전 디스패치.

## 6. 발견 사항 요약

> **#25 반영(2026-12, 줄 번호는 반영 전 기준):** #1 실패 행에 사유(`error`: `schema:`·`api:`)를 적고, `api:` 행만 재개 때 다시 묻는다.
> `schema:` 는 다시 묻지 않는다(best-of-n 방지). 사유 없는 옛 None 행은 `--retry-unknown` 일 때만 다시 묻는다(기본은 기록된 숫자 재현).
> #2 `acc_all_<필드>`·`failed` 열(실패 = 오답) 추가. #3 비재시도 HTTP 오류는 `raise_for_status` 로 멈춘다.
> #4 기본 경로 = Message Batches(`BatchJudge` 제출·폴링 재사용, 생성 재시도 없음), system `cache_control` 블록, 동기는 `--sync`(경고).
> #5 교사 `error` 행은 재개 때 다시 묻는다.

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/news/labelset.py:268-273` | 판정 실패(None, 파싱 실패 또는 비재시도 4xx 로 빈 응답)를 runs 파일에 쓰고 재개 때 완료로 쳐서 다시 시도하지 않는다. | None 행은 재개 대상에 넣거나 오류 사유를 따로 기록. |
| 2 | Medium | `src/swing_it/news/labelset.py:297,304,310-313` | 모든 정확도·F1 의 분모가 파싱 성공 쌍이라 파싱 실패율이 다른 변형끼리 비교하면 실패가 많은 쪽이 유리할 수 있다. | 실패를 오답으로 세는 열(무조건부 정확도)을 함께 반환. |
| 3 | Medium | `src/swing_it/news/labelset.py:65-79` | `_post` 가 비재시도 HTTP 오류(400/401/403 등)를 예외 없이 오류 JSON 으로 돌려줘 빈 텍스트 → 교사 `error`/Haiku None 으로 조용히 기록된다. 5xx 재시도는 이미 처리된 요청을 다시 과금할 수 있다. | 2xx 가 아니면 `raise_for_status`, 계정 오류는 즉시 중단. |
| 4 | Medium | `src/swing_it/news/labelset.py:65-79,222-242` | CLAUDE.md "뉴스 LLM 판정"의 Batch API·`cache_control` 의무와 달리 동기 루프·캐싱 없는 요청이다(평가 도구에 적용되는지 확인 필요). | 적용 대상이면 judge.py 의 배치 경로를 재사용하거나, CLAUDE.md 에 평가 도구 예외를 명시. |
| 5 | Low | `src/swing_it/news/labelset.py:150,256` | 교사 `error` 행을 완료로 쳐 재시도하지 않고, `cmd_eval` 은 그 키를 경고 없이 n 에서 뺀다. | 재개 집합은 `"teacher" in r` 행만으로 계산. |
| 6 | Low | `src/swing_it/news/labelset.py:102-103` | `D.mkdir` 후 `D/labelset/sample.jsonl` 을 연다 — `labelset/` 이 없으면 `FileNotFoundError`. | `LABELSET.mkdir(parents=True, exist_ok=True)`. |
| 7 | Low | `src/swing_it/news/labelset.py:199` | `name` 이 빈 문자열이면 규칙 기준선 subject 가 `partial`. | `name and name in title` 로 통일. |
| 8 | Info | `src/swing_it/news/labelset.py:159` | 교사 비용 단가 하드코딩($4/$20 per M), 캐시·thinking 토큰 미반영(단가 확인 필요). | usage 의 캐시 필드 반영 또는 "대략" 표기 유지. |
| 9 | Info | `src/swing_it/news/labelset.py:238` | `max_tokens` 400 리터럴 — `prompt._MAX_OUTPUT_TOKENS` 와 따로 논다. | 상수 참조. |

## 7. 테스트 커버리지

`tests/test_news_labelset.py` (56줄):
- `test_haiku_request_v2_is_the_live_prompt_with_thinking_off` (`:12-17`): v2 요청 본문 전체 고정(모델·max_tokens·system·thinking·messages).
- `test_haiku_request_file_variant_appends_stripped_addendum` (`:20-23`): 파일 변형의 strip·`\n\n` 결합.
- `test_event_definition_matches_the_prereg` (`:26-32`): 사건 정의 4조건.
- `test_rules_baseline_uses_text_only` (`:35-38`): 규칙 기준선 기본 사례와 주가 보도 판정.
- `test_teacher_rubric_is_the_shared_constant` (`:41-42`): `RUBRIC` 이 prompt 모듈 상수와 동일 객체.
- `test_report_needs_no_haiku45_baseline_by_default` (`:45-56`): 4.5 기준선 기본 끔, v45 없으면 건너뜀, 있으면 열 출력.

덮지 않는 경로: `cmd_sample`(디렉터리 버그 포함), `cmd_teacher`/`_teacher_one`(JSON 추출·rationale 분리·오류 기록), `cmd_eval` 의 재개·None 처리,
`_post` 재시도·비재시도 오류, `V3_EXTRA` 변형, `report` 의 파싱 실패 분모·macro-F1 수치.
