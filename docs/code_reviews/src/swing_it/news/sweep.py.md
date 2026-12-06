# `src/swing_it/news/sweep.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 214줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

토스 종목별 피드 쌍의 **키 규칙·유니버스 선택·장중 순회 도달 재현**을 담은 순수 모듈이다. docstring(`sweep.py:1-16`):

- daytrade-it `application/news/universe.py` (브랜치 `research/news-persistence-judge` @ ba0662a)의 사본이다. 판정 캐시의 쌍 키
  (`live_article_id|code`)와 스윙 2호 1단계 쌍 집합을 **바이트 단위로 재현**하는 데 필요한 것만 옮겼다.
- 쌍 키 앞부분 = `uuid5(NS, "toss:" + md5(build_article_url(newsId))[:12])` 이고, `"toss:" + md5(...)[:12]` 가 quant-airflow
  `news_articles.id` 자체라서 DB id 에서 바로 만든다(`pair_key_article`).
- `simulate_sweep` 은 daytrade-it 운영 순회기(08:00~15:20, 1초 1요청, 유니버스 순서 페이지 → 새 기사 상세 1회)가 15:20 전에 발견하지
  못한 기사를 옛 쌍 생성기가 뺐던 것을 재현한다. 스윙 연구엔 본래 불필요한 장중 제약이지만 1단계 쌍 파일이 거쳤으므로 남겼다
  (`pairs.py` 에서 `sweep=False` 로 끈다).
- "순수 함수만 — 네트워크·DB·I/O 없음"(`sweep.py:15`). 실제로 I/O 호출은 없다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `TOSS_NEWS_NAMESPACE` | 상수 | `UUID("b6a0f6a0-8e3b-4b1a-9b8a-6a2f2f2b9a1a")` | — | 33 |
| `UNIVERSE_SIZE` | 상수 | `300` | — | 36 |
| `MARKET_ETF` | 상수 | `"069500"` — 피드를 받지 않는 지수 ETF | — | 38 |
| `SWEEP_INTERVAL` | 상수 | `timedelta(seconds=1)` | — | 40 |
| `SWEEP_START` | 상수 | `time(8, 0)` | — | 41 |
| `CUTOFF` | 상수 | `time(15, 20)` — 쌍 창 경계이자 순회 중단 시각 | — | 43 |
| `PAGE_SIZE` | 상수 | `20` | — | 45 |
| `build_article_url` | 함수 | `(news_id: str) → str` | — | 48-52 |
| `news_id_from_url` | 함수 | `(url: str\|None) → str\|None` | 없음(파싱 실패는 None) | 55-63 |
| `db_article_id` | 함수 | `(news_id: str) → str` (`"toss:" + md5[:12]`) | — | 66-69 |
| `pair_key_article` | 함수 | `(db_id: str) → str` (uuid5 문자열) | — | 72-74 |
| `live_article_id` | 함수 | `(news_id: str) → str` | — | 77-79 |
| `select_universe` | 함수 | `(daily_values: dict[str, float], size: int=300) → list[str]` | 값이 비교 불가 타입이면 `TypeError` | 82-90 |
| `SweepRequest` | frozen dataclass | `kind: str ("page"\|"detail"), code: str, page: int=1, news_id: str\|None=None` | — | 93-100 |
| `SweepCursor` | 클래스 | `(universe: list[str], stale_before: datetime, page_size: int=20)`; `next_request() → SweepRequest`; `page_result(request, items) → list[str]` | 빈 universe `ValueError`; 순서 위반 `RuntimeError` | 103-158 |
| `page_items` | 함수 | `(listing: Sequence[tuple[datetime, str]], at: datetime, page: int, page_size: int=20) → list[tuple[str, datetime]]` | — | 161-174 |
| `simulate_sweep` | 함수 | `(universe, day: date, arrivals: dict[str, list[tuple[str, datetime]]], stale_before: datetime, start=SWEEP_START, end=CUTOFF, interval=SWEEP_INTERVAL, page_size=PAGE_SIZE, trace: list\|None=None) → dict[str, datetime]` | `RuntimeError`(커서 순서 위반은 구조상 안 남) | 177-214 |

비공개 헬퍼: 없음(`SweepCursor` 의 `_pending`·`_index`·`_awaiting` 은 내부 상태).

## 3. 데이터 흐름

- **입력**
  - `select_universe`: `{code: 거래대금}` — `pairs.load_prices_by_day` 가 만든 전 거래일 `daily_bars_adjusted.trade_value`(백만원, NaN 제거됨).
  - `simulate_sweep`: `universe`(순위 순서 리스트, 069500 포함 가능), `arrivals` = `{code: [(news_id, published_at KST aware)]}`
    (`pairs.day_pairs` 가 창·유니버스·수집 덮음으로 거른 기사), `stale_before` = 전 거래일 15:20 KST.
  - 키 함수: 토스 newsId 또는 DB 기사 id 문자열.
- **처리**
  - 키: `build_article_url` → md5 앞 12자 → `"toss:"+` (`db_article_id`) → uuid5(`pair_key_article`).
  - 유니버스: 6자리 숫자 코드·양수만, (−값, 코드) 정렬, 상위 size (`sweep.py:88-90`).
  - 순회: 합성 시계 `now = day start`, 요청마다 `interval` 진행. 페이지 요청은 그 시각까지 게시된 기사의 최신순 페이지(`page_items`),
    상세 요청은 완료 시각(`now + interval`)을 발견 시각으로 기록(`sweep.py:207-213`).
- **출력**: `{news_id: 발견 시각(aware datetime)}`. 15:20 전에 상세 요청을 시작하지 못한 기사는 키가 없다. 부수효과 없음(`trace` 리스트에 요청을 덧붙이는 것만 선택적).

```
daily trade_value{code:v} ──select_universe──> universe[ordered]
arrivals{code:[(news_id, created)]} ──sort asc──> listings{code:[(created, news_id)]}
                                         │
SweepCursor(universe, stale_before) ─────┤
  loop now=08:00 .. <15:20 step 1s:
    next_request ─ page ─> page_items(listing, now, page) ─> page_result ─> queue details / next page
                 └ detail ─> found[news_id] = now + 1s
                                         v
                              found{news_id: discovered_at}
```

## 4. 의존 관계

- import: 표준 `bisect, datetime, hashlib, json, urllib.parse, collections.deque, collections.abc.Sequence, dataclasses, uuid.UUID/uuid5`;
  외부 `krx_quant_core.market.session.KST`. 내부 모듈 import 없음.
- 이 파일을 쓰는 곳(grep `news.sweep`):
  - `src/swing_it/news/pairs.py:49-58` — `CUTOFF, MARKET_ETF, SWEEP_START, UNIVERSE_SIZE, news_id_from_url, pair_key_article, select_universe, simulate_sweep`.
  - `src/swing_it/news/judgments_db.py:37` — `pair_key_article` (키 역사전·read_judgments 키 생성).
  - `tests/test_news_sweep.py:10`, `tests/test_news_pairs.py:26`, `tests/test_news_judgments_db.py:34`.
  - 총 5곳(코드 2, 테스트 3).

## 5. 함수별 심층 리뷰

### `build_article_url` / `news_id_from_url` (`sweep.py:48-63`)
- URL 은 `json.dumps({"id": news_id}, separators=(",", ":"))` 를 `urlencode` 한 것이다. 이 바이트가 바뀌면 md5 가 바뀌어 DB id 와 쌍 키가 모두 달라진다 — 구분자·`ensure_ascii=False` 가 krx-news-client 원본과 같다는 것은 테스트(`tests/test_news_sweep.py:25-40`)가 고정 벡터로 확인한다.
- 역변환은 `parse_qs` → JSON → `id` 를 `str` 로. 정수 id 가 들어 있어도 문자열이 된다. 예외는 `KeyError, IndexError, ValueError, TypeError` 를 None 으로 삼킨다(`JSONDecodeError` 는 `ValueError` 하위).

### `db_article_id` / `pair_key_article` / `live_article_id` (`sweep.py:66-79`)
- md5 는 식별자 유도용(`noqa: S324` 주석). uuid5 는 단방향이라 `judgments_db.key_map` 이 피드 전체 id 로 역사전을 만든다.
- `live_article_id(n) == pair_key_article(db_article_id(n))` 는 정의상 같다(`tests/test_news_sweep.py:30-33`).

### `select_universe` (`sweep.py:82-90`)
- 필터 `v > 0` 은 NaN 을 자연히 뺀다(NaN 비교는 False). 문자열 값이 섞이면 `TypeError`.
- 069500 을 일부러 남긴다(`:85-86`) — 운영 순회기가 이 목록 순서대로 페이지를 요청하므로 순서·시간 소모 재현에 필요하다. 피드가 없어 쌍은 안 생긴다.
- 6자리 숫자 코드만: 우선주(예: `005935`)는 남고, 영문이 섞인 신형 코드는 빠진다(정보 — 운영 규칙 그대로).
- 거래대금이 같은 종목은 코드 오름차순. 거래정지 종목은 거래대금 0 → 제외. 폐지 종목도 전 거래일에 거래대금이 있으면 포함된다.

### `SweepCursor` (`sweep.py:103-158`)
- 상태: `seen`(그날 상세 요청한 newsId 전역 집합), `_pending`(대기 요청 큐), `_index`(유니버스 순환 위치), `_awaiting`(결과 대기 중인 페이지).
- `next_request`: 큐가 비면 다음 종목 1페이지를 만든다. 페이지 요청이면 `_awaiting` 을 설정해 `page_result` 없이 다음 요청을 막는다(`:129-130`).
- `page_result` (`:140-158`):
  - 새 기사 = id 있음, 오늘 처음, `created >= stale_before`. createdAt 없음(None)은 오래된 것으로 친다.
  - 새 기사마다 상세 요청을 큐에 넣고, 페이지가 꽉 찼고(`len(items) >= page_size`) 전부 새것이면 같은 종목 다음 페이지를 상세 뒤에 붙인다.
  - stale 항목은 `seen` 에 넣지 않는다 → 같은 페이지 반복 방문 때 다시 걸러질 뿐이다.
  - 한 페이지에 같은 id 가 두 번 나오면 두 번째는 seen 으로 걸러져 `len(new) < len(items)` → 다음 페이지로 가지 않는다(운영과 같은 규칙인지 확인 필요 — 원본 사본이므로 같을 것으로 본다).
- 클래스 docstring 은 "live runner 와 공유"라고 적지만 swing-it 에는 live runner 가 없다(daytrade-it 쪽 사정, 정보 수준).

### `page_items` (`sweep.py:161-174`)
- `listing` 은 (createdAt, news_id) 오름차순. `bisect_right(listing, (at, "\U0010ffff"))` 로 `createdAt <= at` 인 마지막 위치를 찾는다 — 같은 시각의 모든 news_id 보다 큰 센티넬이므로 경계가 포함(`<=`)된다.
- 페이지 p 는 뒤에서부터 `page_size` 씩 자른 구간을 최신순으로 뒤집어 돌려준다. 시각이 지나 새 기사가 올라오면 페이지 경계가 밀린다(운영 토스 API 의 오프셋 페이징과 같은 성질로 본다).
- 반환 튜플 순서가 입력과 반대 `(news_id, created)` 이다 — `page_result` 가 그 순서를 기대한다.

### `simulate_sweep` (`sweep.py:177-214`)
- `listings` 는 `arrivals` 로만 만든다. 실제 토스 페이지에는 창 이전(stale) 기사도 섞이지만 그 기사들은 창 기사보다 오래되어 최신순 페이지의 뒤쪽에 온다. 그래서 "꽉 찬 페이지가 전부 새것인가" 판정은 두 경우가 같다(실제: 일부 stale → 멈춤 / 재현: 항목 < 20 → 멈춤).
- 예외: `arrivals` 에 없는 기사(덮이지 않은 종목의 기사, 피드에 있지만 `load_articles` 에서 빠진 기사)는 재현에서 상세 요청 시간을 쓰지 않는다. 실제보다 발견이 빠른 쪽으로 기운다. 1단계 창은 수집이 전부 덮였다(`pairs.py:149-151`).
- 요청 k 는 `start + k*interval` 에 시작하고 `now < stop` 인 동안만 시작한다. 상세 요청이 15:19:59 에 시작하면 발견 시각은 15:20:00 이고 포함된다. 15:19:59 게시 기사는 그 초의 페이지가 보더라도 상세가 15:20 에 시작하므로 빠진다(`tests/test_news_pairs.py:139-147`).
- 08:00~15:20 = 26,400 요청. 하루 계산량은 상수 수준.
- 빈 universe 는 즉시 `{}` (`:197-198`) — `SweepCursor` 의 `ValueError` 를 피한다.
- `assert request.news_id is not None` (`:211`) 은 `python -O` 에서 사라지지만 구조상 detail 요청은 항상 id 를 가진다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/news/sweep.py:199` | 재현 피드 목록이 `arrivals`(덮인 유니버스 종목의 창 기사)로만 만들어져, 덮이지 않은 종목 기사의 상세 요청 시간이 빠진다 — 발견 시각이 운영보다 빠를 수 있다. 1단계 창은 전부 덮여 영향 없음. | docstring 에 전제(“모든 유니버스 종목이 덮였을 때 정확”)를 명시. |
| 2 | Info | `src/swing_it/news/sweep.py:104` | docstring 이 live runner 와 공유한다고 적지만 swing-it 에는 live runner 가 없다. | 출처 설명으로 고치거나 유지(사본 바이트 동일성을 위해 남긴 것이면 그대로). |

그 외 발견 없음.

## 7. 테스트 커버리지

`tests/test_news_sweep.py` (154줄):
- `TestArticleKeys` (`:24-43`): 운영 키 공식 고정 벡터(daytrade-it 실측), db_id 경로 = newsId 경로, URL 왕복과 None·다른 URL 의 None 반환, 서로 다른 id 구분.
- `TestSelectUniverse` (`:46-60`): 값 내림차순·동률 코드 오름차순, size 상한, 비양수·비6자리 제외, 기본 300.
- `TestSweepCursor` (`:76-110`): 종목 순서와 상세가 그 페이지 뒤에 오는 것, 다른 종목에서 본 기사 무비용·stale/undated 건너뜀, 꽉 찬 새 페이지에서 다음 페이지, `page_result` 순서 강제.
- `TestSimulateSweep` (`:112-154`): 상세가 한 간격을 쓰고 발견 = 상세 완료, 게시 전 비가시, 꽉 찬 백로그 페이징, 종료 시각과 stale 제외, 빈 universe·interval.
- 간접: `tests/test_news_pairs.py:139-147` 가 15:19:59 경계를 `day_pairs` 경유로 확인.

덮지 않는 경로: 한 페이지 안의 중복 id, `contentParams` 가 JSON 이 아닌 URL(ValueError 분기), NaN 거래대금 입력.
