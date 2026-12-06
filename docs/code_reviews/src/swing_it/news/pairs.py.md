# `src/swing_it/news/pairs.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 438줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

스윙 2호(뉴스 지속성) 연구의 **판정 쌍 생성기**다. quant-airflow DB 에 옮겨 담긴 토스 종목별 뉴스 피드에서
사건일 d 마다 (기사, 종목) 쌍을 만들고, LLM 판정기(`swing_it.news.judge`)가 읽는 JSONL 쌍 파일로 쓴다.

- 상단 docstring(`pairs.py:1-31`)이 근거다. daytrade-it `scripts/eval/build_universe_events.py --pairs-out`
  (+ 스윙 태그 필터)를 대체하고, 입력이 파일 아카이브(`data/toss_universe_42m/<code>.jsonl`)에서 DB
  (`news_articles`·`news_company_feed`·`news_company_feed_fetches`, quant-airflow migration 015)로 바뀌었다.
- 목표는 **옛 1단계 쌍 파일의 재현**이다. 사건일 d 의 쌍 정의(`pairs.py:18-26`):
  1. 유니버스 = 전 거래일 `trade_value` 상위 N(기본 300), 동률 코드 오름차순.
  2. 기사 창 = createdAt ∈ [전 거래일 15:20, d 15:20) KST.
  3. 쌍 = 기사 피드 종목 ∩ 유니버스 ∩ 그 창을 덮는 수집이 있는 종목.
  4. (기본 켬) 운영 장중 순회기가 d 15:20 전에 발견하지 못한 기사 제외(재현용, `--no-sweep` 으로 끔).
  5. 판정 전 필터(`PairFilter`, 기본 `STAGE1`).
- 출력 키는 옛 파일과 같다(`pairs.py:28-29`). 가격은 정문 `storage.read_prices` 로 읽는다(가드레일 g, `pairs.py:31`).
- 패키지 개요(`src/swing_it/news/__init__.py:8`)는 이 모듈을 "quant-airflow DB(토스 종목별 피드)에서 쌍 파일을 만든다"로 소개한다.
- `research/logs/news_persistence_swing/VERDICT.md:104` 가 "쌍은 `python -m swing_it.news.pairs` 가 만든다"고 적는다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `OPEN` | 상수 | `dt.time(9, 0)` — pre_market/intraday 경계 | — | 60 |
| `TRUNCATED` | 상수 | `frozenset({"page_cap", "max_pages"})` — oldest_at 이후만 덮는 수집 상태 | — | 62 |
| `CALENDAR_CODE` | 상수 | `"005930"` — 거래일 달력 종목 | — | 64 |
| `Article` | frozen dataclass | `db_id: str, news_id: str, title: str, summary: str, published_at: datetime, codes: tuple[str,...], category: str\|None=None` | — | 67-77 |
| `Stock` | frozen dataclass | `name: str, market: str\|None, sector: str\|None` | — | 80-84 |
| `Fetch` | dataclass | `start: datetime, finished_at: datetime, status: str` | — | 87-93 |
| `DayReport` | dataclass | `day, universe, missing, truncated, uncovered, stats: Counter`; `line() → str` | — | 96-113 |
| `fetch_from_row` | 함수 | `(since: date\|str, status: str, oldest_at: datetime\|None, finished_at: datetime) → Fetch\|None` | `ValueError`(since 문자열 파싱 실패) | 119-131 |
| `coverage_from_rows` | 함수 | `(rows: Iterable[tuple]) → dict[str, list[Fetch]]` | 행 길이가 5가 아니면 `ValueError` | 134-143 |
| `covered` | 함수 | `(code: str, coverage: dict\|None, lo: datetime, hi: datetime) → bool` | — | 146-156 |
| `bucket_articles` | 함수 | `(articles: Iterable[Article], trading_days: list[date]) → dict[date, list[Article]]` | — | 159-168 |
| `day_pairs` | 함수 | `(articles, day: date, prev_day: date, universe: list[str], coverage, stocks: dict[str, Stock], *, cfg: PairFilter=STAGE1, sweep: bool=True, report: DayReport\|None=None) → list[dict]` | — (빈 universe 는 `simulate_sweep` 이 먼저 걸러 `SweepCursor` 의 `ValueError` 가 나지 않는다) | 171-252 |
| `parse_days` | 함수 | `(spec: str, trading_days: list[date]) → list[date]` | `ValueError`(ISO 날짜 아님) | 255-261 |
| `build_pairs` | 함수 | `(days, trading_days, values_by_day: dict[date, dict[str, float]], articles, coverage, stocks, *, universe_size=300, cfg=STAGE1, sweep=True, log=print) → list[dict]` | — | 264-296 |
| `load_prices_by_day` | 함수(DB) | `(con, lo: date, hi: date) → (list[date], dict[date, dict[str, float]])` | `read_prices` 의 `AssertionError`(폐지 종목 누락) | 308-321 |
| `load_stocks` | 함수(DB) | `(con) → dict[str, Stock]` | DB 예외 | 324-334 |
| `load_coverage` | 함수(DB) | `(con) → dict[str, list[Fetch]]` | DB 예외 | 337-342 |
| `load_articles` | 함수(DB) | `(con, lo: datetime, hi: datetime, slack: timedelta=7d) → list[Article]` | DB 예외 | 345-383 |
| `main` | CLI | `(argv: list[str]\|None=None) → int` | `SystemExit`(REFUSED, `--strict`, argparse 오류) | 386-434 |

비공개 헬퍼:
- `_aware(t)` (`pairs.py:302-305`) — naive datetime 을 UTC 로 간주해 tzinfo 를 붙인다. None 통과.
- `main` 안의 클로저 `log(line)` (`pairs.py:420-423`) — 출력 후 `--strict` 면 missing≠0 줄에서 종료.

## 3. 데이터 흐름

**입력**
- `daily_bars_adjusted` (`read_prices` 기본 테이블, `storage.py:457`) 의 `code, date, trade_value`.
  `trade_value` 단위는 **백만원**(CLAUDE.md). 여기서는 순위만 쓰므로 단위는 결과에 영향이 없다.
  `read_prices` 는 `end` 없이 불려(`pairs.py:314`) **표 전체**(모든 날짜, 폐지 포함)를 읽는다.
- `stocks(code, name, market, sector)` — 현재 스냅샷. `delisted_stocks(code, name, market)` — 업종 없음.
- `news_company_feed_fetches(code, since, status, oldest_at, finished_at)` — 종목별 수집 원장.
- `news_articles(id, url, title, summary, published_at, collected_at)` — PK 가 (id, published_at) 이라 같은 id 의 판이 여럿일 수 있다(`pairs.py:348`).
- `news_company_feed(article_id, code)` — 기사가 그 종목 피드에 떴다는 사실.
- CLI 인자 `--days`, `--universe-size`, `--no-sweep`, `--strict`, `--db`, 필터 인자(`prefilter.add_filter_args`).

**처리**
1. `main` 이 `--days` 문자열의 첫·끝 원소로 `lo_day`/`hi_day` 를 만든다(`pairs.py:403-404`). 가격은 `lo_day−30일 .. hi_day` 로 자른다(`pairs.py:405`).
2. `load_prices_by_day` (`pairs.py:308-321`): 날짜를 `date` 로 바꾸고(`:315`), 거래일 달력 = 005930 일봉이 있는 날(`:316`, 표 전체 기간),
   창 안의 `trade_value` 가 NaN 이 아닌 행만 `{date: {code: float}}` 로 묶는다(`:317-320`).
3. `parse_days` (`pairs.py:255-261`) 로 거래일만 남긴다. 비면 argparse 오류(`:407-408`).
4. 기사 창 `lo = 첫날의 전 거래일 15:20`, `hi = 끝날 15:20` (`pairs.py:409-411`).
5. `load_coverage` → `coverage_from_rows` → `fetch_from_row`: `done`·`page_cap`·`max_pages` 만 구간으로, 시작은 `since 00:00 KST`,
   잘린 수집은 `max(그것, oldest_at)` (`pairs.py:125-131`). `failed` 는 빈 리스트로만 남는다(`:141-142`). 원장이 비면 REFUSED(`:413-414`).
6. `load_articles` (`pairs.py:345-383`): `[lo−7일, hi+7일)` 로 넓게 읽어(`:355`) id 마다 `(collected_at 또는 published_at, published_at)` 이 가장
   이른 판을 고르고(`:360-362`), 고른 판의 published_at 이 `[lo, hi)` 인 것만 남긴다(`:363`). 피드 종목은 창과 무관하게 전부 모은다(`:364-369`) →
   팬아웃 `related_n`. published_at 은 KST 로 바꾼다(`:379`). `news_id` 는 URL 에서 복원, 실패하면 db_id(`:376`).
7. `build_pairs` (`pairs.py:264-296`): `bucket_articles` 로 기사를 거래일 창에 배정(`bisect_right` on d 15:20 cutoffs — 정확히 15:20 인 기사는 다음
   거래일, `:165`). 각 day 에 대해 전 거래일 `prev` 의 `trade_value` 로 `select_universe` (`:288`) → `day_pairs` → 쌍 키 중복은 처음 나온 날만(`:292-295`).
8. `day_pairs` (`pairs.py:171-252`):
   - 창 재확인 `lo <= published_at < hi` (`:200`).
   - 유니버스 교집합 → `covered` (시작 ≤ lo 이고 finished_at ≥ hi 인 수집이 있어야, `:156`) 로 거른다. 빠진 수는 `excluded_pairs` (`:204`).
   - 순회 재현(`sweep=True`): 남은 (code → [(news_id, published_at)]) 로 `simulate_sweep` (`:210-212`), 발견 못 한 기사는 `unswept` (`:216-218`).
     꺼져 있으면 발견 시각 = published_at.
   - 종목 마스터에 없으면 `not_in_master` (`:223-225`), `skip_reason(title, related_n, cfg)` 이 걸리면 `prefiltered`·`skip:<규칙>` (`:226-230`).
   - 행 생성(`:231-247`): `key = uuid5(db_id)|code`, `body = summary or title`, `session = pre_market if published_at < d 09:00 else intraday`.
   - (발견 시각, key) 로 정렬(`:250`).
9. 결과를 `<out>.tmp` 에 쓰고 `replace` 로 원자 교체(`pairs.py:427-432`).

**출력**
- JSONL 한 줄 = dict: `key(str "uuid|code"), code, name, market, sector, title, body, summary, category(None), day("YYYY-MM-DD"), month("YYYY-MM"),
  session("pre_market"|"intraday"), published_at(ISO, +09:00), related_n(int)`.
- 부수효과: 파일 쓰기(부모 디렉터리 생성), stdout 일별 `DayReport.line()`. DB 는 읽기만(쓰기 SQL 없음). 다만 연결에 `readonly` 세션을 걸지는 않는다.

```
CLI --days ─┐
            v
read_prices(daily_bars_adjusted: code,date,trade_value) ──> trading(005930 days), values{date:{code:tv}}
news_company_feed_fetches ──> coverage{code:[Fetch]}
stocks + delisted_stocks ──> stocks{code:Stock}
news_articles(+feed EXISTS, ±7d) ─(earliest collected version)─> [Article(codes=all feed codes)]
            │
            v
bucket_articles([prev 15:20, d 15:20)) ─> for day: select_universe(values[prev]) ─> day_pairs
   day_pairs: window ∩ universe ∩ covered ─> simulate_sweep(found?) ─> master? ─> skip_reason? ─> row
            v
dedupe by key (first day wins) ─> <out>.tmp ─replace─> <out> (JSONL)
```

## 4. 의존 관계

**import**
- 표준: `argparse, bisect, datetime, json, sys, collections.Counter, collections.abc.Iterable, dataclasses, pathlib.Path`.
- 외부: `krx_quant_core.market.session.KST`. 함수 안 지연 import: `pandas` (`:310`), `swing_it.storage.read_prices` (`:312`),
  `swing_it.storage.connect, db_default, load_env_db` (`:398`).
- 내부: `swing_it.news.prefilter` (`STAGE1, PairFilter, add_filter_args, filter_from_args, skip_reason`, `:48`),
  `swing_it.news.sweep` (`CUTOFF, MARKET_ETF, SWEEP_START, UNIVERSE_SIZE, news_id_from_url, pair_key_article, select_universe, simulate_sweep`, `:49-58`).

**이 파일을 쓰는 곳** (grep `news.pairs` / `from swing_it.news.pairs`, src·scripts·examples·tests·research):
- `src/swing_it/news/import_legacy.py:51` — `load_stocks` (input_hash 재계산의 종목 마스터).
- `tests/test_news_pairs.py:14` — 순수 함수 시험.
- 문서 언급: `src/swing_it/news/__init__.py:8`, `src/swing_it/news/sweep.py:13`, `src/swing_it/news/judge.py:35`,
  `research/experiments/news_persistence_swing.py:8`, `research/logs/news_persistence_swing/VERDICT.md:104`.
- 총 코드 호출자 2곳(import_legacy, 테스트). 운영 진입점은 `python -m swing_it.news.pairs`.

## 5. 함수별 심층 리뷰

### `Article` / `Stock` / `Fetch` (`pairs.py:67-93`)
- `Article.codes` 는 **창과 무관한 전체 피드 종목**이다(`load_articles` 가 `news_company_feed` 를 기사 id 로만 조회). 그래서 `related_n` 은 유니버스 밖 종목도 센다 — docstring(`:13-14`)의 "팬아웃" 의미와 일치.
- `news_id` 주석(`:72`)대로 URL 파싱 실패 시 db_id 를 넣는다. 이 값은 `simulate_sweep` 의 `seen`·동률 정렬 키로 쓰여서, 폴백된 기사는 운영 순회기와 동률 순서가 다를 수 있다(영향은 같은 초에 올라온 기사 사이의 순서뿐).
- `Fetch` 는 frozen 이 아니지만 생성 후 변경하는 코드는 없다.

### `DayReport.line` (`pairs.py:105-113`)
- 고정 순서 키 뒤에 `skip:*` 를 이름순으로 붙인다. `main` 의 `--strict` 가 이 문자열 형식(`" missing 0 "`)에 기대므로(`:422`) 형식을 바꾸면 strict 가 조용히 꺼진다.

### `fetch_from_row` (`pairs.py:119-131`)
- `since` 가 문자열이면 앞 10자만 ISO 로 읽는다. `status` 가 `done`/`page_cap`/`max_pages` 가 아니면 None.
- 잘린 수집(`page_cap`·`max_pages`)인데 `oldest_at` 이 None 이면 since 00:00 부터 덮는다고 본다 — 상한에 걸렸는데 가장 오래된 시각을 모르면 과대 추정이다. 원장 스키마상 잘린 수집에 oldest_at 이 늘 있는지는 확인 필요.
- 시작은 KST 자정, `oldest_at` 은 `_aware` 로 UTC 가 붙은 값과 비교된다 — 둘 다 aware 라 비교는 정확하다.

### `coverage_from_rows` (`pairs.py:134-143`)
- `failed` 만 있는 종목도 키는 만든다(빈 리스트). `day_pairs` 의 `report.missing` 은 `not coverage.get(c)` 라서 이 종목을 "원장에 없음"으로 센다 — docstring 의 "failed 는 못 받았다" 와 같은 취급.

### `covered` (`pairs.py:146-156`)
- 조건: 어떤 수집이 `start <= lo` **그리고** `finished_at >= hi`. 두 조건이 같은 수집 하나에서 동시에 성립해야 한다. 여러 수집이 이어 붙어 창을 덮는 경우(앞쪽은 A, 뒤쪽은 B)는 덮지 않았다고 본다 — 보수적이다.
- `finished_at` 은 수집이 끝난 시각이다. 토스 피드가 "그 시각까지 게시된 기사"를 모두 보여준다는 전제다. 수집 시점 이후에 소급 게시(createdAt 이 과거)된 기사는 원장으로는 알 수 없다.
- `coverage=None` 은 전부 덮였다고 본다(테스트·파일 입력용).

### `bucket_articles` (`pairs.py:159-168`)
- `bisect_right(cutoffs, published_at)` — 정확히 d 15:20 인 기사는 d+1 창으로 간다(반열린 구간 `[prev 15:20, d 15:20)` 과 일치, `tests/test_news_pairs.py:86-91` 가 확인).
- 첫 거래일 cutoff 이전 기사는 i=0 → `days[0]` 로 배정된다. `main` 에서는 trading 이 표 전체 달력이라 실해 없다.
- 마지막 cutoff 이후 기사는 버린다.

### `day_pairs` (`pairs.py:171-252`)
- 핵심 순서: 창 → 유니버스 → 수집 덮음 → 순회 도달 → 마스터 → 사전필터. 순회 재현은 **사전필터 전**에 돌아 걸러질 기사도 순회 시간을 쓴다 — 운영 순회기가 필터와 무관하게 상세를 요청했으므로 재현으로서 맞다.
- `arrivals` 에는 **덮인 종목만** 들어간다(`:208-209`). 유니버스에 있지만 덮이지 않은 종목은 `simulate_sweep` 에서 빈 페이지가 되어 상세 요청 시간을 쓰지 않는다. 실제 순회기는 그 종목 기사에도 상세 요청을 했을 것이므로, 덮이지 않은 종목이 있는 날엔 재현이 운영보다 빨리 발견한다(낙관 쪽). docstring(`:149-151`)대로 1단계 창은 전부 덮였으니 1단계 재현에는 영향이 없다.
- `skip_reason` 은 기사에만 의존하는데 종목마다 다시 부른다(`:226`). 결과는 같고 통계는 쌍 단위로 세는 의도와 맞다.
- `session`: 전날 15:20~자정 기사도 `pre_market` 이다. 출력 키 의미 그대로이며, 하류가 "당일 장전"으로 읽으면 오해 소지가 있다.
- `published_at` 출력은 `astimezone(KST)` — 이미 KST 이지만 무해.
- 정렬 키 `(discovered, key)` — sweep 꺼짐이면 published_at. 동일 발견 시각 기사들은 key(uuid 문자열) 순.
- 경계: 빈 universe → members 비어 candidates 없음, `simulate_sweep` 은 빈 universe 를 즉시 반환(`sweep.py:197-198`). 빈 articles → `[]`.

### `parse_days` (`pairs.py:255-261`)
- 범위는 양끝 포함, 거래일만. 쉼표 목록은 비거래일을 조용히 버린다.

### `build_pairs` (`pairs.py:264-296`)
- 전 거래일이 없으면 log 후 건너뛴다(`:284-286`). `values_by_day.get(prev, {})` 가 비면 universe 가 빈 리스트 → 쌍 0, 경고 없음.
- 키 중복 제거는 날짜 순회 순서 기준 첫 등장. `bucket_articles` 가 기사를 한 날에만 배정하므로 실제로 중복이 생길 경로는 `days` 에 같은 날이 두 번 들어간 경우뿐이다(`parse_days` 는 `set` 으로 이미 막는다).

### `_aware` (`pairs.py:302-305`)
- naive 를 UTC 로 본다. psycopg2 는 `timestamptz` 를 aware 로 돌려주므로 해당 컬럼이 timestamptz 면 이 분기는 타지 않는다. 컬럼이 `timestamp without time zone` 에 KST 를 담는다면 9시간 어긋난다 — quant-airflow migration 015 스키마 확인 필요(이 레포에는 스키마가 없다).

### `load_prices_by_day` (`pairs.py:308-321`)
- `read_prices(con, cols=("code","date","trade_value"))` 를 `end` 없이 부른다 → 표 전체를 메모리로 읽고 나서 Python 에서 자른다. `read_prices` docstring(`src/swing_it/storage.py:479-483`)은 `None` 을 "옛 호출 그대로 표 전체(오염 구간 포함)"로 규정한다.
- **NXT/애프터마켓 오염**: 2026-09-14 이후 일봉 거래량에 애프터마켓 체결이 섞였고(CLAUDE.md "데이터 함정"), `trade_value` 도 같은 집계일 가능성이 크다(확인 필요). `--days` 가 그 뒤 날짜를 포함하면 유니버스 순위가 오염된 거래대금으로 정해진다. 막는 장치가 없다.
- 거래일 달력은 005930 일봉이 있는 날이다. 005930 이 거래정지된 날(확인 필요 — 2018 액면분할 정지 등)은 달력에서 빠지지만 뉴스 창(2023-03~)과는 겹치지 않는다.
- 폐지 종목은 `read_prices` 가 포함을 검사하고, 폐지 백필 행의 trade_value 는 close×volume 근사(`docs/GUARDRAILS.md:178`)다.

### `load_stocks` (`pairs.py:324-334`)
- 폐지 마스터 먼저, 현재 마스터가 덮어쓴다. 코드 재사용(폐지 후 같은 코드 신규 상장)이면 현재 이름이 과거 기사에 붙는다.
- `stocks` 는 **현재 스냅샷**이다(CLAUDE.md). 종목명·업종이 바뀌면 프롬프트 입력(`build_prompt` 의 name·sector)이 판정 당시와 달라져 `input_hash` 가 바뀐다 — `import_legacy.py:16-17` 가 이 "원천 차이"를 따로 가린다.

### `load_coverage` (`pairs.py:337-342`)
- 원장 전체를 읽는다. `oldest_at`·`finished_at` 을 `_aware` 로 정규화한다.

### `load_articles` (`pairs.py:345-383`)
- ±7일 slack 으로 같은 id 의 다른 판을 함께 읽고, `collected_at`(없으면 published_at) 가장 이른 판을 고른다 — docstring(`:12`)의 lookahead 방지 규칙.
- 첫 판의 published_at 이 창에서 7일 넘게 떨어져 있으면 그 판은 조회되지 않고 나중 판이 선택된다(확인 필요: 토스 수정으로 createdAt 이 7일 이상 바뀌는 사례가 있는지). 그 경우 "먼저 본 판" 규칙이 깨진다.
- `rank = (coll or pub, pub)`: collected_at 이 NULL 인 판과 아닌 판이 섞이면 서로 다른 의미의 시각을 비교한다. 정보 수준.
- 기사 id 는 5,000개씩 `ANY(%s)` 로 피드 종목을 조회(`:365-369`).
- title/summary None → `""`. summary 가 빈 기사는 `day_pairs` 에서 body = title.

### `main` (`pairs.py:386-434`)
- `lo_day`/`hi_day` 는 `--days` 의 **첫·끝 원소**다(`:403-404`). 쉼표 목록이 정렬되지 않았으면 가격 창(`:405`)이 일부 날의 전 거래일을 놓쳐 그날 universe 가 비고 쌍 0 이 경고 없이 나온다.
- `prev_first = trading[bisect_left(trading, days[0]) - 1]` (`:409`): `days[0]` 이 달력 첫날이면 인덱스 −1 이 마지막 거래일로 감겨 `lo > hi` 가 된다. 달력이 DB 전체라 실제로는 거의 불가능하다.
- `--strict` 는 `missing` 만 본다(`:422`). `uncovered`(원장에는 있지만 창을 덮지 못함)는 막지 않는다.
- 쓰기는 tmp → replace 원자 교체. 실패 시 tmp 가 남을 수 있다.
- DSN 은 `--db` 또는 `load_env_db()`/`db_default()`. `con.set_session(readonly=True)` 는 걸지 않는다(CLAUDE.md 는 읽기 전용 연결을 권한다) — 이 모듈은 SELECT 만 하므로 실해는 없다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Medium | `src/swing_it/news/pairs.py:314` | `read_prices` 를 `end` 없이 불러 표 전체를 읽고, 2026-09-14 이후 날짜를 `--days` 로 주면 애프터마켓이 섞인 거래대금으로 유니버스를 정한다(trade_value 오염 여부는 확인 필요). 오염 구간 거부 장치가 없다. | `end=hi_day` 를 넘기고(`check_price_end` 가 오염 구간을 거부), 오염 구간이 필요하면 정규장 재구성 경로를 명시적으로 쓴다. 표 전체 로드도 함께 줄어든다. |
| 2 | Low | `src/swing_it/news/pairs.py:403-405` | 쉼표 목록의 첫·끝 원소로 가격 창을 정해 정렬 안 된 목록이면 일부 날 universe 가 비어 쌍 0 이 조용히 나온다. | `parse_days` 결과의 min/max 로 창을 잡거나, `values_by_day` 에 prev 가 없으면 log 경고. |
| 3 | Low | `src/swing_it/news/pairs.py:422` | `--strict` 가 로그 문자열 형식(`" missing 0 "`)에 의존하고 `uncovered` 는 보지 않는다. | `DayReport` 객체로 판정하고 필요하면 uncovered 도 기준에 넣는다. |
| 4 | Low | `src/swing_it/news/pairs.py:355,363` | ±7일 slack 밖에 있는 첫 판은 조회되지 않아 나중 판이 선택될 수 있다(확인 필요). | id 기준으로 모든 판을 먼저 고른 뒤 창 필터를 건다(2단계 쿼리). |
| 5 | Low | `src/swing_it/news/pairs.py:302-305` | naive 시각을 UTC 로 간주. 해당 컬럼이 KST naive 면 9시간 어긋난다(스키마 확인 필요). | 컬럼 타입을 확인해 주석으로 고정하거나 naive 입력 시 예외. |
| 6 | Info | `src/swing_it/news/pairs.py:208-212` | 덮이지 않은 유니버스 종목은 순회 재현에서 상세 요청 시간이 빠져 발견이 운영보다 빠르다. 1단계 창은 전부 덮여 영향 없음. | docstring 에 한 줄 명시. |
| 7 | Info | `src/swing_it/news/pairs.py:324-334` | 종목 마스터가 현재 스냅샷이라 재생성 시 name/sector 가 바뀌면 input_hash 가 바뀐다. | `import_legacy` 의 원천 차이 처리와 같은 문맥으로 문서화(현재도 import_legacy 에 있음). |
| 8 | Info | `src/swing_it/news/pairs.py:129-130` | 잘린 수집에 `oldest_at` 이 None 이면 since 자정부터 덮는다고 본다(과대 추정 가능). | 잘린 수집 + oldest_at None 이면 덮지 않음으로 처리 검토. |

## 7. 테스트 커버리지

`tests/test_news_pairs.py` (171줄)이 순수 함수를 덮는다.
- `TestCoverage` (`:57-83`): `done` 이 since 자정부터 덮음, `page_cap` 이 oldest_at 부터, `failed`·원장 없음은 안 덮음, finished_at ≥ hi 조건.
- `test_bucket_articles_assigns_each_article_to_one_window` (`:86-91`): 15:19 / 15:20 경계.
- `TestDayPairs` (`:94-153`): 창 양끝·유니버스·덮음·행 모양·`session`·body 폴백·`missing`/`uncovered` 집계, `related_n` 이 전체 피드 종목 수이고 팬아웃 규칙을 구동함, STAGE1 필터 사유 집계, `not_in_master`, 순회 재현이 15:19:59 기사를 빼는 것, (발견, 키) 정렬.
- `test_build_pairs_uses_previous_trading_day_universe_and_dedupes` (`:156-165`), `test_parse_days_range_and_list_restricted_to_trading_days` (`:168-171`).

덮지 않는 경로: DB 함수 전부(`load_prices_by_day`, `load_stocks`, `load_coverage`, `load_articles` 의 판 선택·slack), `_aware`, `main`(`--strict`, REFUSED, 날짜 창 계산, 원자 쓰기), `TRUNCATED` 의 `max_pages`, 잘린 수집 + oldest_at None.
