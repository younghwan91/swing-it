# `src/swing_it/news/prompt.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 303줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할
뉴스 LLM 판정의 **입력(프롬프트)과 출력(스키마)을 고정하는 순수 모듈**이다. I/O 와 네트워크가 없다. 예외는 `read_addendum` 의 파일 읽기 하나다(16~17줄).

- 출처(3~9줄): daytrade-it `anthropic_client.py`(브랜치 `research/news-persistence-judge` @ ba0662a)의 `_SYSTEM`·`_USER_TEMPLATE`·`build_prompt`·`MATERIAL_TYPES`·`ArticleFeatures`·`parse_features`·`SchemaError`·`_MAX_OUTPUT_TOKENS`, 그리고 `universe.py` 의 `judgment_input_hash` 를 바이트 그대로 옮겼다.
- 고정해야 하는 이유(7~9줄): 판정 캐시 행은 (모델, system, user) 해시로 검증된다. 문자열이 한 글자만 바뀌어도 기존 판정 36,171 행이 전부 "다른 입력" 이 된다. `tests/test_news_prompt.py` 가 sha256 고정값으로 이것을 지킨다.
- 스윙 2호 확장(11~14줄): 사전등록(`research/logs/news_persistence_swing/VERDICT.md`)의 판정 프롬프트는 운영 `_SYSTEM` 뒤에 `"\n\n" + r3.strip()` 을 붙인 것이다. 그 r3 가 `ADDENDUM_R3` 다.
- 설계 원칙(16줄): 프롬프트에 시세 판단 언어가 없다. LLM 은 기사 사실 필드만 채우고, 점수는 코드(`ArticleFeatures.score`)가 계산한다.

## 2. 공개 API
| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `PROMPT_VERSION` | 상수 `str` | `"v2"` | — | 28 |
| `MATERIAL_TYPES` | 상수 `tuple[str, ...]` | 재료 유형 9개(수주·실적·신약·증설·정책·테마·루머·지분·기타) | — | 32 |
| `SUBJECT_LEVELS` | 상수 | `("main","partial","mention")` | — | 43 |
| `PERSISTENCE_LEVELS` | 상수 | `("one_off","multi_quarter","structural")` | — | 44 |
| `FRESHNESS_LEVELS` | 상수 | `("repeat","follow_up","new")` | — | 45 |
| `SCALE_LEVELS` | 상수 | `("unknown","small","medium","large")` | — | 46 |
| `SchemaError` | 예외 클래스(`ValueError` 하위) | — | — | 73 |
| `ArticleFeatures` | frozen dataclass | 필드 10개: `subject: str`, `reports_price_move: bool`, `material_type: str`, `persistence: str`, `specificity: int`, `freshness: str`, `surprise: int`, `sentiment_direction: int`, `sentiment_strength: int`, `scale_vs_size: str` | — | 77 |
| `ArticleFeatures.magnitude` | 메서드 | `() → float` ∈ [0, 1] | 범주 밖 값이면 `KeyError`(파서를 거치면 생길 수 없다) | 92 |
| `ArticleFeatures.score` | 메서드 | `() → float` ∈ [−1, 1] | 같음 | 101 |
| `parse_features` | 함수 | `(raw: str \| dict[str, Any]) → ArticleFeatures` | `SchemaError` | 148 |
| `build_prompt` | 함수 | `(*, code: str, name: str, market: str\|None, sector: str\|None, title: str, body: str, category: str\|None) → tuple[str, str]` (system, user) | `code`·`name`·`title`·`body` 가 `None` 이면 `AttributeError` | 207 |
| `DEFAULT_MODEL` | 상수 | `"claude-haiku-5-5"` | — | 232 |
| `system_with_addendum` | 함수 | `(system: str, addendum: str\|None) → str` | — | 239 |
| `read_addendum` | 함수 | `(path: str\|Path\|None) → str\|None` | 파일 없음 `FileNotFoundError` | 244 |
| `ADDENDUM_R3` | 상수 `str` | 사전등록 보충 r3 원문 | — | 253 |
| `RUBRIC` | 상수 `str` | 정답지(교사 라벨) 채점표 | — | 275 |
| `judgment_input_hash` | 함수 | `(model: str, system: str, user: str) → str` (sha256 hex 64자) | — | 291 |

비공개 헬퍼·상수:
- `_CATEGORICAL` (48) — 범주형 필드 → 허용 문자열 집합.
- `_NUMERIC` (55) — 정수형 필드 → 허용 값(`specificity` 0~3, `surprise` 0~2, `sentiment_direction` −1/0/1, `sentiment_strength` 0~3).
- `_BOOLEAN` (61) — `("reports_price_move",)`.
- `_PERSISTENCE_SCORE`·`_SCALE_SCORE`·`_MAGNITUDE_WEIGHTS`·`_MAGNITUDE_MAX` (63~70) — magnitude 가중치와 정규화 분모. 분모는 0.5·2 + 0.3·3 + 0.2·3 = 2.5 다.
- `_extract_json_object(text) → dict` (112) — 응답 텍스트에서 첫 JSON 객체를 중괄호 짝으로 잘라 낸다.
- `_as_int(name, value) → int` (132), `_as_bool(name, value) → bool` (139) — 형 변환, 실패하면 `SchemaError`.
- `_SYSTEM` (174), `_USER_TEMPLATE` (182) — 운영 v2 프롬프트 원문. 이름은 비공개지만 `judge.py:75-76`·`judgments_db.py:31-33`·`labelset.py:36`·tests 가 import 한다. 사실상 공개 API 다.
- `_MAX_OUTPUT_TOKENS = 400` (233) — `judge.py:75`·`judgments_db.py:31` 이 import 한다.

## 3. 데이터 흐름
- 입력
  - `build_prompt`: 호출자가 넘기는 쌍 필드다. 쌍 파일(`swing_it.news.pairs` 생성, JSONL)의 `code`·`name`·`market`·`sector`·`title`·`body`·`category` 가 그대로 들어간다(`judge.py:168-176`). `category` 는 토스 피드에 분류가 없어 보통 `None` 이다(`pairs.py:29`).
  - `parse_features`: Message Batches 결과의 `message.content` 중 text 블록을 이은 문자열(`judge.py:737-740`), 또는 이미 파싱된 dict.
  - `read_addendum`: 파일 경로(보통 `research/logs/news_persistence_swing/prompt_r3.txt`).
- 처리
  1. `build_prompt` (207~228): `_USER_TEMPLATE.format(...)` 로 user 문자열을 만든다. `code`·`name`·`title`·`body` 는 `.strip()`, `market`·`sector` 의 None 은 `"-"`, `category` 의 None 은 `""` 이다. `material_types` 는 `" / ".join(MATERIAL_TYPES)` 다. system 은 항상 `_SYSTEM` 그대로 돌려준다. 보충은 호출자가 `system_with_addendum` 으로 붙인다.
  2. `system_with_addendum` (239~241): `system + "\n\n" + addendum`. addendum 이 None 이거나 빈 문자열이면 system 그대로다.
  3. `judgment_input_hash` (291~303): (model, system, user) 각각을 UTF-8 로 인코딩하고, 8바이트 big-endian 길이 + 본문 순서로 sha256 에 넣는다. 경계 모호성이 없다("ab"+"c" ≠ "a"+"bc").
  4. `parse_features` (148~169): 필수 필드 10개가 다 있는지 먼저 확인한다(151~153). 그다음 범주형은 `str(v).strip()` 이 허용 집합 안인지, 정수형은 `_as_int` 결과가 허용 값 안인지, 불리언은 `_as_bool` 로 본다. 남는 필드는 무시한다.
  5. `ArticleFeatures.score` (101~109): `subject == "mention"` 이면 0이다. 아니면 `s = direction × strength/3 × (0.5 + 0.5·magnitude)` 를 계산하고, `freshness == "repeat"` 이면 절반으로 줄이고, [−1, 1] 로 자른다.
- 출력
  - `build_prompt` → `(system, user)` 두 문자열.
  - `parse_features` → `ArticleFeatures`. 판정기는 `{**asdict(features), "score": features.score()}` 를 캐시와 원장의 `output` 으로 쓴다(`judge.py:750`).
  - 부수효과 없음. `read_addendum` 만 파일을 읽는다.
- 날짜·as-of·shift·결측: 이 모듈은 시간 축을 다루지 않는다. 결측은 문자열 단계에서만 처리한다. 프롬프트 쪽은 `market`/`sector` None → `"-"`, `category` None → `""` 이고, 파서 쪽은 필드가 없거나 값이 None 이면 `SchemaError` 다(None 은 `"None"` 문자열이 되어 허용 집합 밖이다).

```
pair(JSONL) ──build_prompt──> (_SYSTEM, user)
                                  │ system_with_addendum(+ "\n\n" + ADDENDUM_R3.strip())
                                  v
                    judgment_input_hash(model, system, user) ──> input_hash (캐시·원장 키)
                                  │
                     [judge.py: Message Batches 요청]
                                  v
LLM 응답 text ──_extract_json_object──> dict ──parse_features──> ArticleFeatures
                                                                   │ .score() / .magnitude()
                                                                   v
                                              {"subject",...,"score"}  (v2 행)
```

## 4. 의존 관계
- import: 표준 라이브러리만 쓴다(`hashlib`, `json`, `dataclasses.dataclass/fields`, `pathlib.Path`, `typing.Any`). 내부 모듈 의존은 없다. 순수 모듈이라 순환 위험이 없다.
- 이 파일을 쓰는 곳(grep 결과):
  - `src/swing_it/news/judge.py:74-84` — `_MAX_OUTPUT_TOKENS`, `_SYSTEM`, `DEFAULT_MODEL`, `SchemaError`, `build_prompt`, `judgment_input_hash`, `parse_features`, `read_addendum`, `system_with_addendum`
  - `src/swing_it/news/judgments_db.py:30-36` — `_MAX_OUTPUT_TOKENS`, `_SYSTEM`, `_USER_TEMPLATE`, `ADDENDUM_R3`, `system_with_addendum` (judge 정의 `V2R3_HAIKU55`·`V2_HAIKU55`, `judgments_db.py:81`)
  - `src/swing_it/news/labelset.py:35-41` — `_SYSTEM`, `RUBRIC`, `SchemaError`, `build_prompt`, `parse_features` (사용처 113, 142~143, 223, 249~250)
  - `src/swing_it/news/import_legacy.py:52` — `build_prompt`, `judgment_input_hash` (사용처 112~114, 119~121)
  - tests: `tests/test_news_prompt.py:14`, `tests/test_news_judge.py:30`, `tests/test_news_judgments_db.py:33`, `tests/test_news_labelset.py:6`, `tests/test_news_import_legacy.py:14`
  - 총 9개 파일(src 4, tests 5). research·scripts·examples 에서 직접 import 하는 곳은 없다.

## 5. 함수별 심층 리뷰

### `ArticleFeatures` (77~109)
- 하는 일: 한 (기사, 종목) 쌍의 추출 필드 10개를 담는 불변 값 객체다.
- `magnitude()` (92~99): `0.5·persistence + 0.3·scale + 0.2·specificity` 를 계산하고 `_MAGNITUDE_MAX = 2.5` 로 나눈다. persistence 는 one_off/multi_quarter/structural = 0/1/2, scale 은 unknown/small/medium/large = 0/1/2/3, specificity 는 0~3 이다. 범위는 [0, 1] 이다.
- `score()` (101~109): "평가된 v2 규칙" 이다(102줄 docstring). 불변식은 다음과 같다.
  - `subject == "mention"` → 정확히 0.0.
  - `sentiment_direction == 0` 또는 `sentiment_strength == 0` → 0. 다만 direction −1·strength 0 이면 `-1 × 0.0 = -0.0` 이 나온다. 비교(`== 0`)에는 영향이 없고 JSON 에는 `-0.0` 으로 찍힌다.
  - 최대 절댓값은 strength 3·magnitude 1·new 일 때 1.0 이다. `max/min` 클램프(109)는 수학적으로 걸릴 일이 없는 안전장치다.
  - `freshness == "repeat"` 이면 ×0.5. `surprise`·`material_type`·`reports_price_move` 는 점수에 쓰이지 않는다. 하류 연구(스윙 2호)가 직접 쓰는 필드다.
- 전제: 생성자는 값 검증을 하지 않는다. `parse_features` 를 거치지 않고 만든 인스턴스에서 범주 밖 값이 들어오면 `magnitude` 가 `KeyError` 를 낸다.

### `SchemaError` (73~74)
- `ValueError` 하위다. docstring 은 "caller's cue to retry" 라고 한다. swing-it 판정기는 즉시 재시도하지 않는다. 오류 파일에 남기고(`judge.py:742`) 다음 표본에서 `MAX_ATTEMPTS`(3)까지 다시 뽑힐 수 있게 할 뿐이다. 운영 원본의 문구가 그대로 남은 것이다.

### `_extract_json_object` (112~129)
- 하는 일: 첫 `{` 부터 중괄호 깊이를 세어 짝이 맞는 첫 객체를 `json.loads` 한다. 코드펜스나 앞뒤 설명문을 견딘다(`tests/test_news_prompt.py:96` 이 코드펜스를 시험한다).
- 경계값
  - `{` 가 없으면 `SchemaError("No JSON object")`. 짝이 안 맞으면(예: `max_tokens` 400 에서 잘린 응답) `SchemaError("Unterminated")`.
  - 깊이를 셀 때 JSON 문자열 안의 중괄호를 구분하지 않는다. 이 스키마의 값은 전부 열거형 토큰이라 실제로 문제가 되지 않는다. 다만 모델이 JSON 앞 설명문에 `{` 를 쓰면(예: "{name} 기준") 그 지점부터 파싱해서 `SchemaError` 가 난다. 시스템 프롬프트가 "출력은 JSON 객체 하나뿐" 이라고 지시하므로 영향은 작다.
  - 객체가 여러 개면 첫 객체만 쓴다.

### `_as_int` (132~136) / `_as_bool` (139~145)
- `_as_int`: `int(str(value).strip())` 이다. `"2"`·`" 2 "`·`"+1"` 은 받고, `2.0`(`"2.0"`)·`True`(`"True"`)·`None` 은 거절한다. 거절은 보수적인 방향이다.
- `_as_bool`: bool 은 그대로 쓰고, 그 밖에는 소문자로 바꾼 `"true"`/`"false"` 만 받는다. `0`/`1` 은 거절한다.

### `parse_features` (148~169)
- 흐름은 §3 의 4번이다. 검증 순서는 누락 필드 → 범주형 → 정수형 → 불리언이다. 첫 위반에서 `SchemaError` 를 던진다.
- dict 입력도 그대로 받는다(`labelset` 이 쓰는 경로가 아니라 테스트 편의). JSON 배열이 오면 `_extract_json_object` 가 첫 `{` 부터 객체를 자르므로 배열 안 첫 객체를 쓰게 된다.
- 남는 키는 조용히 무시한다. `labelset.py:142` 는 교사 응답의 `rationale` 을 따로 꺼내 쓰고, 그 키가 있어도 파싱이 깨지지 않는 것이 이 동작 덕분이다.

### `_SYSTEM` / `_USER_TEMPLATE` (174~204)
- 바이트 고정 대상이다. `tests/test_news_prompt.py:51-52` 가 sha256 으로 고정한다.
- `_USER_TEMPLATE` 의 예시 JSON 은 `{{ }}` 로 이스케이프돼 있다(204). `str.format` 은 템플릿의 중괄호만 해석하고 치환 값 안의 중괄호는 건드리지 않는다. 그래서 기사 본문에 `{` 가 있어도 안전하다.
- 기사 텍스트가 user 턴에, 고정 지시문이 system 에 있다. 레포 규칙("고정 지시문은 `cache_control` 붙은 system 으로, 건마다 다른 부분만 user 로")과 맞다. 다만 운영 v2 `_SYSTEM` 만으로는 Haiku 5.5 최소 캐시 길이(512토큰)보다 짧다. 캐시가 실제로 걸리는 것은 r3 보충을 붙였을 때다(`judge.py:26-27`, 보충 포함 ≈1,044 토큰 실측).

### `build_prompt` (207~228)
- 반환 system 은 항상 `_SYSTEM` 이다. 보충 결합은 호출자 책임이다. `judge.build_request`(`judge.py:177`)와 `judgments_db.V2R3_HAIKU55`(`judgments_db.py:81`)가 같은 `system_with_addendum` 을 쓰므로 결합 방식이 한 곳에서 정해진다.
- 경계값: `title=""`·`body=""` 면 빈 칸이 들어간 프롬프트가 된다. 판정기는 `body=pair.get("body") or ""` 로 넘긴다(`judge.py:174`). 쌍 생성기는 body 가 없을 때 제목으로 채운다(`pairs.py:29`).
- `category=None` 은 `"분류: "` 뒤가 빈 줄이 된다. 운영 v2 와 바이트를 맞추려는 것이고 테스트가 고정한다(`tests/test_news_prompt.py:86`).

### `DEFAULT_MODEL` / `_MAX_OUTPUT_TOKENS` (232~233)
- `claude-haiku-5-5`(2026-10-12 결정)는 레포 규칙 "모델은 `claude-haiku-5-5` 만" 과 맞다. 출력 상한 400토큰이고, 실측 출력은 쌍당 ~97토큰이다(`judge.py:31`).
- thinking·temperature 설정은 이 모듈에 없고 `judge.request_params`(`judge.py:199-208`)에 있다.

### `system_with_addendum` (239~241) / `read_addendum` (244~248)
- `read_addendum` 은 UTF-8 로 읽어 `strip()` 한다. 빈 파일이면 `None`(보충 없음)이다. 빈 보충 파일이 조용히 "운영 v2" 로 바뀐다는 뜻이다. 다만 judge 이름이 `v2-haiku55` 로 바뀌므로(`judge_spec`) 원장 쪽에서 섞이지는 않는다.

### `ADDENDUM_R3` (251~271) / `RUBRIC` (274~288)
- `ADDENDUM_R3` 는 `RUBRIC` 전체 + 빈 줄 + "subject 계열사 규칙" 세 줄이다(253~266 과 275~288 이 같은 텍스트).
- 251~252줄 주석은 "바이트 사본(파일 끝 줄바꿈 포함; 결합할 땐 strip)" 이라고 적는다. 그런데 상수는 줄바꿈 없이 `…보지 않는다.` 로 끝나고, 커밋된 `research/logs/news_persistence_swing/prompt_r3.txt` 도 마지막 바이트가 `.` 이다(끝 줄바꿈 없음, `od -c` 로 확인). `tests/test_news_judgments_db.py:53` 은 `ADDENDUM_R3 == path.read_text()` 를 단언하고 통과하는 상태다. 그러니 주석의 "줄바꿈 포함" 이 틀렸다. 동작에는 영향이 없다. 결합 전에 항상 `strip()` 한다.
- `RUBRIC` 은 `labelset` 교사 라벨 채점표다(`tests/test_news_prompt.py:53` 이 해시로 고정).

### `judgment_input_hash` (291~303)
- 길이 프레이밍(8바이트 big-endian)으로 (model, system, user) 를 이어 해시한다. 경계 혼동이 없다(`tests/test_news_prompt.py:122-129`).
- **평문 system** 으로 계산한다는 전제가 있다. `judge.request_input_hash`(`judge.py:224-227`)는 `cache_control` 블록을 평문으로 되돌린 뒤 이 함수를 부른다. 그래서 캐싱을 켜고 끄는 것과 무관하게 해시가 같다.
- params(`max_tokens`·`thinking`)는 해시에 들어가지 않는다. 그 차이는 judge 이름(`judgments_db.JudgeSpec.identity`)이 가른다.

## 6. 발견 사항 요약
| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/news/prompt.py:251-252` | 주석은 `ADDENDUM_R3` 가 파일의 "파일 끝 줄바꿈 포함" 바이트 사본이라고 한다. 그러나 상수와 커밋된 `prompt_r3.txt` 둘 다 끝 줄바꿈이 없다(`tests/test_news_judgments_db.py:53` 가 완전 일치를 단언한다). | 주석을 "끝 줄바꿈 없음" 으로 고친다. 상수는 해시 고정 대상이므로 손대지 않는다. |
| 2 | Info | `src/swing_it/news/prompt.py:112-129` | 중괄호 깊이 계산이 JSON 문자열을 구분하지 않는다. JSON 앞 설명문에 `{` 가 있으면 `SchemaError` 가 난다. 현 스키마 값은 열거형이라 실제 위험은 작다. | 유지해도 된다. 고친다면 `json.JSONDecoder().raw_decode` 를 각 `{` 위치에서 시도한다. 운영 바이트 사본 범위 밖인 파서 로직이라 해시와는 무관하다. |
| 3 | Info | `src/swing_it/news/prompt.py:105` | direction −1·strength 0 이면 `score()` 가 `-0.0` 을 낸다. 비교에는 영향이 없고 JSON 에 `-0.0` 으로 남는다. | 무시해도 된다. 필요하면 `+ 0.0` 으로 정규화한다(캐시 행 호환을 확인한 뒤). |
| 4 | Info | `src/swing_it/news/prompt.py:74` | `SchemaError` docstring "caller's cue to retry" 는 운영 원본 문구다. swing-it 판정기는 즉시 재시도하지 않고 `MAX_ATTEMPTS` 로 센다(`judge.py:103`, `judge.py:742`). | docstring 을 바꿔도 해시에는 영향이 없다. 맞게 고친다. |
| 5 | Info | `src/swing_it/news/prompt.py:28`, `:174`, `:233` | `PROMPT_VERSION` 은 어디서도 쓰지 않는다(grep 0건). `_SYSTEM`·`_USER_TEMPLATE`·`_MAX_OUTPUT_TOKENS` 는 밑줄 이름인데 다른 모듈 3곳이 import 한다. | 바이트 고정 때문에 이름을 바꾸기 어렵다면 공개 별칭을 두거나 `__all__` 로 의도를 적는다. 쓰지 않는 상수는 지운다. |

Critical·High·Medium·Low 발견은 없다. 운영 v2 바이트 사본과 해시 계약은 테스트로 고정돼 있고, 레포 규칙(Haiku 5.5 단일 모델, 고정 지시문을 system 에, 기사를 user 에)과 맞다.

## 7. 테스트 커버리지
- `tests/test_news_prompt.py` (129줄)
  - `test_prompt_strings_are_byte_identical_to_the_live_v2_prompt` (50): `_SYSTEM`·`_USER_TEMPLATE`·`RUBRIC` sha256, `MATERIAL_TYPES`, `_MAX_OUTPUT_TOKENS == 400`, `DEFAULT_MODEL`.
  - `test_prereg_addendum_r3_is_the_committed_file` (59): r3 파일 해시.
  - `test_reproduces_a_real_stage1_cache_row_hash` (63): 1단계 실제 캐시 행(롯데지주 2025-08-29)의 `input_hash` 재현. 프롬프트·보충·해시 전체 회귀다.
  - `test_build_prompt_renders_fallbacks_and_strips` (81): None → `"-"`/`""`, strip.
  - `test_addendum_join_and_none` (90), `test_parse_features_accepts_fenced_json_and_scores` (96), `test_parse_features_rejects_schema_violations` (112, 범주 밖·범위 밖·bool 아님·누락 4종), `test_parse_features_rejects_no_json` (117), `test_judgment_input_hash_covers_model_system_and_user` (122).
- `tests/test_news_judgments_db.py:39-54`: `ADDENDUM_R3` 가 커밋 파일과 완전히 같고, `V2R3_HAIKU55.system_prompt == _SYSTEM + "\n\n" + ADDENDUM_R3.strip()` 이다.
- `tests/test_news_labelset.py:42`: `labelset.RUBRIC is RUBRIC`.
- 덮지 않는 경로
  - `_extract_json_object` 의 "Unterminated" 분기(잘린 응답)와 JSON 파싱 실패 분기.
  - `_as_int` 의 문자열 수 `"2"` 허용, `_as_bool` 의 문자열 `"true"` 허용.
  - `score()` 의 `repeat` 감쇠, 음수 방향, `-0.0`. `magnitude()` 의 경계(0, 1).
  - `read_addendum` 의 빈 파일 → `None`.
