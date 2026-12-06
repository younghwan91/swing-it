# AUDIT_MASTER — swing-it 정적 코드 감사

> 기준 커밋 `3cb8f1c`(main), 2026-12-06. 대상: `src/swing_it/**` 65개 파일, `scripts/*.py`, `examples/`, 설정 파일,
> `research/signals/`. 실행 없이 정적으로만 감사했다(시험·린터·인터프리터를 돌리지 않음). 버그·보안 감사, 성능·데드코드 감사,
> 아키텍처 매핑을 따로 수행한 뒤 통합했다. Critical·High 와 diff 를 단 항목은 통합 단계에서 원문 줄을 다시 읽어 확인했다.
>
> **진행 상황:** 무엇이 고쳐졌고 남은 항목을 어떤 우선순위·이슈로 추적하는지는 [`ROADMAP.md`](ROADMAP.md)에 있다.

## 등급 기준

| 등급 | 뜻 |
|---|---|
| Critical | 데이터 손실·비밀 유출·운영 중단이 지금 일어난다 |
| High | 공개·운영 경로가 틀린 숫자를 내거나 돈이 샌다 |
| Medium | 잠재 버그(특정 입력·실행 위치에서 발현), 정책 위반, 핫패스 성능·메모리 |
| Low | 위생 — 경계 사례, 문서·주석 드리프트, 미선언 의존성, 데드 코드 |

**Critical 은 없다.** High 3건은 `fix/audit-critical-high` PR 에서 고친다. Medium 이하는 아래 로드맵의 권고로 남긴다.
Medium 일부(H 와 같은 파일의 `market_cap_asof` as-of, `hedge` ADV 선행)는 고치면 기존 판정의 숫자가 바뀌므로 재검증 계획과 함께 따로 다룬다.

## 요약표

| ID | 등급 | 위치 | 분류 | 한 줄 |
|---|---|---|---|---|
| H1 | High | `src/swing_it/strategies/pead.py:199-215, :317` | 버그 | `sw-pead` 시총 = **수정주가** 종가 × 그 시점 주식수 → 분할 이전 시총이 분할 비율만큼 작다 |
| H2 | High | `src/swing_it/strategies/pead.py:305` | 데이터 오염 | `sw-pead` 가 `end=` 없이 읽어 2026-09-14~ 애프터마켓 오염 종가·거래대금을 쓴다 |
| H3 | High | `src/swing_it/news/judge.py:90` | 비용 | 판정 캐시 경로가 현재 디렉토리 상대경로 → 다른 위치에서 실행하면 이미 판정한 쌍을 다시 제출·과금 |
| M1 | Medium | `src/swing_it/storage.py:807-833, :883-918` | 버그·선행 정보 | `market_cap_asof[_bulk]` 가 키움 수정주가(`daily_bars`) 종가를 원 종가로 쓰고, 주식수 `knowledge_date` 를 무시 |
| M2 | Medium | `src/swing_it/storage.py:250-264` | 보안·운영 | `connect()` 가 Postgres 세션을 읽기 전용으로 걸지 않고 `connect_timeout` 도 없다 |
| M3 | Medium | `src/swing_it/news/labelset.py:65-79, :268` | 오류 처리 | 4xx 응답을 "파싱 실패" 행으로 기록하고 다시 시도하지 않아 평가 지표가 조용히 줄어든다 |
| M4 | Medium | `src/swing_it/news/labelset.py:65-69, :128-134` | 정책 | 동기 `/v1/messages` 루프, `system` 에 `cache_control` 없음 (뉴스 LLM 규칙: 배치·캐싱 의무) |
| M5 | Medium | `scripts/check_pipeline_mutations.py:63-68` | 상태 오염 | 변이를 실제 작업 트리에 쓰고 `finally` 로 되돌림 — 강제 종료 시 가드 제거본이 남고, 운영 체크아웃에서 돌리면 라이브 마운트가 그걸 import |
| M6 | Medium | `src/swing_it/book/riskmodel.py:113-121` | 레이스 | 피클 캐시를 최종 경로에 직접 씀 — 중단 시 잘린 파일이 이후 모든 실행을 막는다 |
| M7 | Medium | `src/swing_it/storage.py:495-497` | 경계값 | SQLite 에서 `end="20260913"` 이 가드는 통과하고 문자열 비교로 오염 구간 전체를 돌려준다 |
| M8 | Medium | `src/swing_it/strategies/pead.py:252-253` | 선행 정보 | `recommend_holdings` 가 `asof` 와 무관하게 **최신** 주식수를 쓴다 |
| M9 | Medium | `src/swing_it/strategies/hedge.py:74-77` | 선행 정보 | 당일 유니버스를 거르는 ADV 가 당일 거래대금을 포함 |
| M10 | Medium | `src/swing_it/features/fundamentals.py:126, :135-136` | 엣지 케이스 | DB 의 `avail_date` NULL → `"None"` 문자열 → `ValueError` (다음 줄 `dropna` 에 못 닿음) |
| M11 | Medium | `src/swing_it/features/fundamentals.py:45-59, :154-181` | 성능 | 종목별 `merge_asof` 루프 × 정정 구간 수, 루프 안 전체 복사 |
| M12 | Medium | `src/swing_it/price_adjust.py:589-592` | 메모리 | 운영 재구축이 570만 행을 튜플 리스트로 만든다(1.5~2GB) |
| M13 | Medium | `src/swing_it/strategies/pead.py:313,316` | 성능 | `sw-pead` 가 같은 YoY 패널을 두 번 만든다 |
| M14 | Medium | `src/swing_it/features/volatility.py:56-58`, `strategies/hedge.py:74-75` | 성능 | 종목마다 파이썬 람다를 부르는 groupby rolling |
| M15 | Medium | `src/swing_it/storage.py:633, :680, :743` | 성능 | 읽을 때마다 600만 행 `code` 열 `astype(str)` 복사 |
| L1 | Low | `src/swing_it/storage.py:432-437` | 백엔드 차이 | SQLite `read_earnings` 가 `knowledge_date` NULL 행을 버림(Postgres 는 유지) |
| L2 | Low | `src/swing_it/storage.py:540` | 사용성 | `read_supply_demand(con)` 기본 열에 `individual` → 항상 `AssertionError` |
| L3 | Low | `src/swing_it/features/universe.py:40` | 단위 | 주석 "10000 = 10억" — 백만원 단위로 10000 은 100억 |
| L4 | Low | `src/swing_it/strategies/pead.py:307-309` | 이식성 | `= ANY(%(c)s)` 는 Postgres 전용 — 기본 SQLite 에서 가치 경로가 죽는다 |
| L5 | Low | `src/swing_it/features/catalysts.py:59` | 자원 누수 | `with sqlite3.connect()` 는 닫지 않는다 |
| L6 | Low | `src/swing_it/pipeline/gate.py:493-547` | 레이스 | `record_stage` 동시 실행 시 같은 `prev` 로 두 줄 → `LedgerCorrupt` |
| L7 | Low | `src/swing_it/storage.py:44` | 설정 파싱 | `startswith("KR_QUANT_DB")` 가 `KR_QUANT_DB_ADMIN=` 도 잡는다 |
| L8 | Low | `src/swing_it/engine/panels.py:115-126, :139-141` | 상태 오염 | 캐시가 DataFrame 원본을 돌려줌 — 호출자가 고치면 캐시가 오염 |
| L9 | Low | `src/swing_it/news/pairs.py:409` | 경계값 | `bisect_left(...) - 1` 이 0 일 때 마지막 거래일로 감김 → 빈 결과를 조용히 씀 |
| L10 | Low | `.gitignore` | 위생 | `.env.*`, `.claude/settings.local.json`, `graphify-out/`, `*.pkl` 이 레포 규칙에 없다 |
| L11 | Low | `src/swing_it/news/judge.py:993-1001` | 보안 위생 | 키가 없으면 형제 레포 `../quant-airflow/.env` 를 직접 파싱 |
| L12 | Low | `pyproject.toml` | 의존성 | `numpy`(src 30개 파일이 직접 import) 미선언, `optuna` 어느 extra 에도 없음 |
| L13 | Low | 여러 곳 | 데드 코드 | 정의 줄 외 참조 0: `_newey_west_t`, `PROMPT_VERSION`, `NAVER_SUPPLY_COLS`, `CAP_BAND` |
| L14 | Low | 문서 | 드리프트 | `__init__` docstring(`viz/`·스크리너), `docs/guide.md`·`alpha-research.md` 의 구조·린트 표, `.gitignore` 주석 |
| L15 | Low | `src/swing_it/engine/panels.py:57,62,94-99`, `news/judge.py:761-766`, `news/pairs.py:315-317` | 성능 | 소규모: 중복 pivot, 캐시 키 해시, 행마다 파일 열기, 600만 날짜 객체화 |

---

## 1. 치명적 버그·엣지 케이스

### H1 — `sw-pead` 시총이 분할 이전에 틀린다 · High
`src/swing_it/strategies/pead.py:199-215`(`market_cap_panel`), `:305`, `:317`

`main()` 은 `read_prices` 로 **수정주가 표**(`daily_bars_adjusted`) 종가를 읽어 `market_cap_panel(prices, shares)` 에 넘긴다.
`market_cap_panel` 은 그 종가에 **그 시점** 주식수(`shares_outstanding_history` as-of)를 곱한다.

- 수정주가는 분할 이전 가격을 분할 비율로 나눠 둔 값이다. 그런데 그 시점 주식수는 분할 전 숫자다.
- 그래서 1:5 분할 종목은 분할 이전 모든 날의 시총이 1/5 로 나온다.
- 이 시총이 `combined_signal` 의 E/P 분모다. 따라서 `sw-pead` 가치 가중(기본값, `--no-value` 아닐 때)의 순위가 분할 종목에서 틀어진다.
- 정정 G21-1 의 규약 "시총 = 원 종가 × 그 시점 주식수"와 어긋난다.
- **`daily_bars` 도 원 종가가 아니다.** 키움 수정주가를 여러 번 내려받아 이어 붙인 표다(`price_adjust.py:5-9`).
  원 종가는 `supply_demand.close`(확정치, 네이버 폐지 백필 행 포함)다. 그래서 고칠 때는 정문 `read_supply_demand` 로 읽는다.
- 함께 고칠 것: 주식수나 종가가 0 이하인 행도 그대로 곱해진다. 그러면 시총이 0 이 되어 E/P 가 inf 가 된다. 이런 행은 결측으로 떨어뜨린다.

```diff
@@ def market_cap_panel(prices, shares):
-    mc["market_cap"] = mc["close"] * mc["shares"]
+    # 종가·주식수 0 이하는 결측이다(0 은 "미보고") — 0 시총은 E/P 분모에서 inf 가 된다.
+    mc["market_cap"] = (mc["close"] * mc["shares"]).where((mc["close"] > 0) & (mc["shares"] > 0))
@@ def main():
+    raw_close = None
+    if not args.no_value:
+        raw_close = read_supply_demand(con, cols=("code", "date", "close"), end=args.end)
+        raw_close = raw_close[raw_close["code"].isin(codes)].copy()
+        raw_close["date"] = raw_close["date"].astype(str)
     con.close()
@@
     sig = None if args.no_value else combined_signal(
-        ea, market_cap_panel(prices, shares), dates, value_weight=args.value_weight)
+        ea, market_cap_panel(raw_close, shares), dates, value_weight=args.value_weight)
```

### H2 — `sw-pead` 가 애프터마켓 오염 구간을 읽는다 · High
`src/swing_it/strategies/pead.py:305`

`read_prices(con, cols=…)` 를 `end=` 없이 불러 표 전체를 읽는다.

- 2026-09-14 이후 고가·저가·종가·거래량·거래대금에는 애프터마켓 체결이 섞여 있다. 시가만 정상이다.
- 그래서 재현 CLI 의 수익률, ADV 하한, 신호가 그 날짜부터 오염된다.
- `read_prices` docstring 은 `None` 을 "옛 러너 호환"으로 남겨 두었다. 하지만 현재 성적을 출력하는 CLI 가 그 기본값을 쓰면 안 된다.

```diff
+#: 정규장 값만 있는 마지막 날 — 이 뒤는 애프터마켓이 섞였다(price_adjust.AFTERMARKET_FROM).
+LAST_CLEAN_DAY = (pd.Timestamp(AFTERMARKET_FROM) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
@@
+    ap.add_argument("--end", default=LAST_CLEAN_DAY,
+                    help=f"가격 상한(포함). {AFTERMARKET_FROM} 이후는 애프터마켓 오염이라 read_prices 가 거부한다")
@@
-    prices = read_prices(con, cols=("code", "date", "close", "trade_value"))
+    prices = read_prices(con, cols=("code", "date", "close", "trade_value"), end=args.end)
```
같은 패턴은 `src/swing_it/news/pairs.py:313`·`research/signals/contrarian_retail.py:67` 에도 있다. 다만 pairs 는 거래대금만 거르개로 쓰고,
contrarian_retail 은 판정이 끝난 러너라 결과를 바꾸지 않으려고 둔다. Medium 로드맵 항목이다.

### H3 — 뉴스 판정 캐시 경로가 현재 디렉토리 기준 · High
`src/swing_it/news/judge.py:90`

`RUNS = Path("data/eval/judge_runs")` 는 현재 디렉토리 상대경로다. 바로 옆의 `ADDENDUM`(`:92`)은 `REPO` 를 기준으로 잡혀 있다.

- 이미 판정한 쌍을 건너뛰는 근거는 이 디렉토리의 `judgments.jsonl`·`errors.jsonl`·상태 파일이다(`judge.py:40-43`).
- 그래서 레포 루트가 아닌 곳(크론, `$HOME`, 다른 레포)에서 `python -m swing_it.news.judge --run …` 을 돌리면 모든 쌍이 미판정으로 보인다. 결과적으로 다시 제출되고 다시 과금된다.
- DB 원장은 성공 행을 덮어쓰지 않으므로 데이터는 상하지 않는다. 돈만 샌다.

```diff
-RUNS = Path("data/eval/judge_runs")
+RUNS = REPO / "data" / "eval" / "judge_runs"
```

### Medium

**M1 `market_cap_asof[_bulk]` 의 종가와 as-of** — `src/swing_it/storage.py:807-833`, `:883-918`

- 종가를 `daily_bars` 에서 읽는다. 그런데 `daily_bars` 는 원 종가가 아니라 내려받은 덩어리마다 기준이 다른 키움 수정주가다(`price_adjust.py:5-9`).
  예: docstring 의 118000 2026-03-25 는 `daily_bars.close=2410`, `supply_demand.close=241` 이다.
  그래서 덩어리를 받은 뒤 기업행동이 있었던 날의 시총이 그 배수만큼 틀린다. 원 종가는 `supply_demand.close` 다(DB 로 커버리지 확인 필요).
- 주식수를 `date <= d` 로만 고르고 `knowledge_date` 를 보지 않는다.
- Postgres 표는 (code, date) 에 여러 버전을 담는다(`price_adjust.read_shares:552-571` 가 `knowledge_date` 로 정렬한다).
- 그래서 `ORDER BY date DESC LIMIT 1` 이 동률에서 임의의 버전을 돌려준다. 그 버전이 `d` 뒤에 알게 된 정정일 수도 있다.
- 사용처는 `research/experiments/inst_flow_accel_gate.py` 다. 고치면 판정 숫자가 바뀔 수 있으니 재검증과 함께 한다.

```diff
-        f"WHERE code={ph} AND date<={ph} ORDER BY date DESC LIMIT 1",
-        (code, date),
+        f"WHERE code={ph} AND date<={ph} AND (knowledge_date IS NULL OR knowledge_date<={ph}) "
+        f"ORDER BY date DESC, knowledge_date DESC NULLS LAST LIMIT 1",
+        (code, date, date),
```
(SQLite 는 열 존재를 먼저 확인한다 — `read_shares` 와 같은 방식. `_bulk` 는 `knowledge_date` 를 함께 읽어 요청일 이후 버전을 버리고 `kind="stable"` 정렬 뒤 `merge_asof`.)

**M2 `connect()` 읽기 전용 아님** — `src/swing_it/storage.py:250-264`

- 공유 운영 DB 를 읽기·쓰기 세션으로 연다. 레포 규칙은 `set_session(readonly=True)` 다.
- 정당한 쓰기는 `price_adjust --rebuild-db` 와 `news/judgments_db` 둘뿐이다.
- 기본값을 바꾸면 운영 DAG(`weekly_price_adjust`)의 쓰기 경로가 깨질 수 있다. 그래서 쓰는 두 곳에 `readonly=False` 를 먼저 명시하고, quant-airflow 호출부를 확인한 뒤 기본값을 바꾼다.

```diff
-def connect(db_path: str | Path | None = None) -> Any:
+def connect(db_path: str | Path | None = None, *, readonly: bool = True) -> Any:
@@
-        con = psycopg2.connect(db_path)
+        con = psycopg2.connect(db_path, connect_timeout=10)
+        con.set_session(readonly=readonly)
```

**M3 labelset 4xx 를 조용히 삼킴** — `src/swing_it/news/labelset.py:65-79`

- `_post` 는 재시도 대상(429·5xx)이 아닌 상태 코드, 즉 400·401·403·404 를 받아도 `r.json()` 을 그대로 돌려준다.
- 그 결과 `{"key": k, "v": None}` 이 기록된다. `:268` 이 이미 기록된 키를 완료로 보므로 다시 시도하지 않는다.
- 결국 parsed 수가 줄고 정밀도·재현율이 조용히 바뀐다.

```diff
             if r.status_code in (429, 500, 502, 503, 529):
                 raise httpx.HTTPStatusError("retry", request=r.request, response=r)
+            r.raise_for_status()   # 4xx = 계정·요청 오류 — 파싱 실패로 기록하지 않고 멈춘다
             return r.json()
```
(`except` 절은 `TransportError`·재시도 대상 `HTTPStatusError` 만 잡도록 좁힌다.)

**M4 labelset 의 뉴스 LLM 규칙 위반** — `src/swing_it/news/labelset.py:65-69`, `:128-134`, `:236-242`

- ThreadPool 8개로 동기 `/v1/messages` 를 호출하고, `system` 을 문자열로 보낸다(`cache_control` 없음).
- 모델 id·`thinking` 끄기·`temperature` 미전송은 맞다.
- 고치는 방향: `judge.build_request` 로 요청을 만들고 `BatchJudge` 로 제출한다. 최소한 `system` 은 캐시 블록으로 감싼다.

```diff
@@ labelset.py:236-242 (Haiku 평가 요청)
     return {
         "model": "claude-haiku-5-5",
         "max_tokens": 400,
-        "system": system,
+        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
         "thinking": {"type": "disabled"},
         "messages": [{"role": "user", "content": user}],
     }
```

**M5 변이 시험이 실제 작업 트리를 고친다** — `scripts/check_pipeline_mutations.py:63-68`

- 변이 대상에는 `src/swing_it/storage.py`(가드 제거)와 `research/logs/pead_optimizer/PIPELINE.jsonl` 이 있다.
- 되돌리기는 `finally` 에 있다. SIGKILL·OOM 으로 죽으면 `finally` 가 돌지 않아 변이본이 그대로 남는다.
- `~/git/swing-it` 은 quant-airflow 가 `/opt/swing-it:ro` 로 라이브 마운트한다. 거기서 돌리면 그 사이 DAG 가 가드가 지워진 storage 를 import 한다.
- CI 에서는 안전하다.

```diff
-    return 1 if run_mutations(REPO, args.spec) else 0
+    with tempfile.TemporaryDirectory() as tmp:
+        work = Path(tmp) / "repo"
+        shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git", "data", ".venv"))
+        return 1 if run_mutations(work, args.spec) else 0
```
(린트 (k) 가 `origin/main` 과 비교하므로 `.git` 이 필요한 시험이 있는지 먼저 확인한다.)

**M6 riskmodel 피클 캐시 원자성** — `src/swing_it/book/riskmodel.py:113-121`

```diff
-    with keyed.open("wb") as f:
-        pickle.dump(models, f)
+    tmp = keyed.with_suffix(keyed.suffix + f".tmp{os.getpid()}")
+    with tmp.open("wb") as f:
+        pickle.dump(models, f)
+    os.replace(tmp, keyed)
```

**M7 SQLite 에서 오염 가드 우회** — `src/swing_it/storage.py:495-497`

- `check_price_end` 는 `"20260913"` 같은 형식도 날짜로 받아 통과시킨다.
- 그런데 SQL 에는 원래 문자열이 그대로 바인딩된다.
- SQLite 의 `date` 는 `YYYY-MM-DD` 문자열이다. `'2026-12-31' <= '20260913'` 이 참이라 오염 구간 전체가 돌아온다(`-` 가 `0` 보다 앞에 정렬된다).

```diff
-        check_price_end(end)
+        end = check_price_end(end).strftime("%Y-%m-%d")
```

**M8 `recommend_holdings` 최신 주식수** — `src/swing_it/strategies/pead.py:252-253`

```diff
-    sh = shares.rename(columns={shares.columns[-1]: "sh"}).sort_values("date").groupby("code")["sh"].last()
+    s = shares.rename(columns={shares.columns[-1]: "sh"})
+    s = s[s["date"].astype(str) <= str(dates[t])]
+    sh = s.sort_values("date", kind="stable").groupby("code")["sh"].last()
```

**M9 hedge ADV 가 당일 포함** — `src/swing_it/strategies/hedge.py:74-77`

엔진의 `_trailing_adv` 는 당일을 뺀다. 이 함수는 당일을 넣는다. 그래서 큰 거래·큰 등락이 난 날 하한을 넘은 종목이 시장 대용과 베타 헤지에 과대 반영된다.
고치면 regime·hedge 판정 숫자가 바뀐다 → 재검증과 함께 한다.

```diff
-            lambda s: s.rolling(adv_window, min_periods=adv_window).mean())
+            lambda s: s.rolling(adv_window, min_periods=adv_window).mean().shift(1))
```

**M10 `avail_date` NULL 크래시** — `src/swing_it/features/fundamentals.py:126`, `:135-136`

```diff
-    ea["_avail"] = pd.to_datetime(ea[avail_col].astype(str).str.replace("-", ""), format="%Y%m%d")
+    ea["_avail"] = pd.to_datetime(ea[avail_col].astype("string").str.replace("-", ""),
+                                  format="%Y%m%d", errors="coerce")
```

### Low

- **L1** `storage.py:432-437` SQLite `read_earnings` 는 `knowledge_date = (SELECT MAX(...))` 를 쓴다. 그래서 NULL 로 백필된 옛 행이 빠진다. `COALESCE(e.knowledge_date,'') = (SELECT MAX(COALESCE(x.knowledge_date,'')) …)` 로 맞춘다.
- **L2** `storage.py:540` 기본 열에서 `individual` 을 뺀다: `_SUPPLY_READ_COLS = ("code", "date", "foreign_", "institution")`. 지금 호출자는 모두 `cols` 를 명시하므로 영향이 없다.
- **L3** `features/universe.py:40` 주석을 `# 20d ADV ≥ 100억 (백만원 단위: 10000 = 100억)` 으로 고친다. 사전등록 상수라 값은 그대로 둔다. 호출자 0.
- **L4** `strategies/pead.py:307-309` 주식수 조회를 storage 헬퍼로 옮긴다(SQLite 호환 `IN (…)`).
- **L5** `features/catalysts.py:59` `with contextlib.closing(sqlite3.connect(...)) as con:` 로 연결을 닫는다.
- **L6** `pipeline/gate.py:493-547` `fcntl.flock(LOCK_EX)` 로 읽기부터 덧붙이기까지 감싼다.
- **L7** `storage.py:44` `line.removeprefix("export ").startswith("KR_QUANT_DB=")` 로 접두 일치를 정확히 한다.
- **L8** `engine/panels.py:115-126` 캐시 반환값을 `.copy()` 하거나 읽기 전용이라고 문서화한다.
- **L9** `news/pairs.py:409` `i = bisect_left(...)` 가 0 이면 `ap.error(...)` 로 멈춘다.
- **L13** 데드 심볼 4개는 §4 에 정리했다.

## 2. 성능·리소스 병목

| ID | 위치 | 문제 | 수정 | 결과 동일? |
|---|---|---|---|---|
| M11 | `features/fundamentals.py:45-59, 154-181` | 종목 3천 개 × 정정 구간 수만큼 `merge_asof`; 루프마다 `ea[plain]`·`ea[~plain]` 재생성·복사 | (a) 두 부분집합을 루프 밖에서 한 번 만든다 (b) `merge_asof(by="code")` 한 번으로 | (a) 바이트 동일 (b) `test_earnings_bitemporal`·`test_parity_pead` 로 동치 확인 필요 |
| M12 | `price_adjust.py:589-592` | 570만 행 × 9필드 튜플 리스트(1.5~2GB)가 입력·조정 프레임과 동시에 산다 | `itertuples` 반복자를 그대로 `_upsert` 에 넘기고 행 수는 `n=len(sub)` 로 전달 | DB 행 동일. quant-airflow 호출 시그니처 호환 유지 |
| M13 | `strategies/pead.py:313,316` + `features/fundamentals.py:290` | 같은 YoY 패널 두 번 생성 | `combined_signal(..., yoy=None)` 인자 추가, `main` 이 만든 패널 전달 | 동일 |
| M14 | `features/volatility.py:56-58`, `strategies/hedge.py:74-75` | 종목마다 람다 호출 | `groupby(...).rolling(...).std().droplevel(0)` | 부동소수 동치 확인 필요 |
| M15 | `storage.py:633, 680, 743` | `set(df["code"].astype(str))` 가 600만 행 복사 | `{str(c) for c in df["code"].unique()}` | 동일 |
| L15 | `engine/panels.py:57,62` | 같은 프레임 `pivot_table` 두 번 | 값 두 개를 한 번에 pivot | 확인 필요 |
| L15 | `engine/panels.py:94-99` | 캐시 조회마다 600만 행 해시 두 번 | `code`·`date` 해시를 한 번만 | 캐시 결과 동일 |
| L15 | `news/judge.py:761-766` | 결과 행마다 `mkdir`+open/close | 파일당 한 번 열고 `writelines` | 바이트 동일 |
| L15 | `news/pairs.py:315-317` | 600만 날짜를 파이썬 `date` 객체로(≈300MB) | 창 안 행만 변환 | 확인 필요 |

M11 의 (b) 안(전체 벡터화) diff 는 아래와 같다.

```diff
 def _asof_yoy(ea, dates, value_col):
-    frames = []
-    right_template = pd.DataFrame({"date": dates})
-    for code, g in ea.groupby("code", sort=False):
-        merged = pd.merge_asof(right_template, g.rename(columns={value_col: "yoy"})[["_avail", "yoy"]],
-                               left_on="date", right_on="_avail", direction="backward")
-        merged["code"] = code
-        merged["age_days"] = (merged["date"] - merged["_avail"]).dt.days
-        frames.append(merged[["code", "date", "yoy", "age_days"]])
-    if not frames:
+    codes = ea["code"].dropna().unique()
+    if len(codes) == 0:
         return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
-    return pd.concat(frames, ignore_index=True)
+    d = dates.to_numpy()
+    left = pd.DataFrame({"code": np.repeat(codes, len(d)), "date": np.tile(d, len(codes)),
+                         "_pos": np.arange(len(codes) * len(d))}).sort_values("date", kind="stable")
+    right = ea[["code", "_avail", value_col]].rename(columns={value_col: "yoy"})
+    m = pd.merge_asof(left, right, left_on="date", right_on="_avail", by="code", direction="backward")
+    m = m.sort_values("_pos", kind="stable").reset_index(drop=True)
+    m["age_days"] = (m["date"] - m["_avail"]).dt.days
+    return m[["code", "date", "yoy", "age_days"]]
```

바꾸지 말아야 할 것: `book/nulls.py:60-67` 부트스트랩 이중 루프와 `validation/ic.py:129-141` 순열 널.
벡터화하면 RNG 소비 순서가 바뀌어 숫자가 달라지고, 그러면 사전등록을 새로 해야 한다.

메모리: `engine/panels.py:136` `PANEL_CACHE` 는 pivot 4개(≈200MB)로 상한이 있어 문제는 아니다. 데이터셋을 바꾸는 러너는 끝에서 `PANEL_CACHE.clear()` 를 권한다.

## 3. 운영 안정성·보안

| 항목 | 상태 | 근거 |
|---|---|---|
| 하드코딩 비밀 | 없음 | src·scripts·examples 전수. `.env.example` 은 빈 값 |
| API 키 로깅 | 없음 | `news/judge.py` 는 키를 헤더로만 쓴다 |
| 형제 레포 비밀 파일 읽기 (L11) | 있음 | `news/judge.py:993-1001` 가 `ANTHROPIC_API_KEY` 가 없으면 `../quant-airflow/.env` 를 파싱한다. 권고: 환경 변수만 받고 없으면 멈춘다 |
| DB 읽기 전용 (M2) | 미강제 | `storage.connect()`. `scripts/compare_price_adjust.py` 만 `readonly=True`·`statement_timeout` 을 건다 |
| DB 연결 타임아웃 | 없음 | `psycopg2.connect(db_path)` — `connect_timeout` 권고 |
| 외부 API 타임아웃·재시도·백오프 | judge 양호, labelset 부분 | judge: 120초, 429·5xx 최대 6회 지수 백오프(상한 300초), 배치 생성은 5xx·전송 오류에 재시도하지 않는다(`SubmitUncertain` — 중복 과금 방지). labelset: 180초, 4회 고정 대기, 4xx 를 삼킨다(M3) |
| SQL 주입 | 없음 | 모든 쿼리가 바인딩 파라미터. 표·열 이름은 모듈 상수뿐 |
| `.gitignore` (L10) | 보강 필요 | 아래 diff |
| `print` 대신 로거 | 해당 없음 | src 의 `print` 는 모두 CLI `main()`(pead, price_adjust, news CLI) 안에 있다 — 화면 출력이 제품이다. 라이브러리 경로에는 없다 |

```diff
 # 비밀키
 .env
+.env.*
+!.env.example
+.claude/settings.local.json
+
+# 로컬 도구 산출물
+graphify-out/
+*.pkl
```

## 4. 데드 코드·의존성

정의 줄 말고는 레포 전체(src·scripts·examples·tests·research·docs·pyproject)에 참조가 없는 심볼:

| 심볼 | 위치 | 권고 |
|---|---|---|
| `_newey_west_t` | `src/swing_it/strategies/pead.py:39` | 삭제 (같은 호환 별칭 `_panel`·`_resolve_signal`·`_summarize` 는 쓰인다) |
| `PROMPT_VERSION` | `src/swing_it/news/prompt.py:28` | 삭제하거나 요청 해시에 엮는다 — 실제 스키마 판은 `judgments_db` 의 `output_schema="v2"` |
| `NAVER_SUPPLY_COLS` | `src/swing_it/storage.py:547` | 문서용 상수 — 유지하거나 docstring 으로 옮긴다 |
| `CAP_BAND` | `src/swing_it/features/universe.py:43` | `tests/test_universe.py:45` 가 같은 값을 하드코딩한다 → 시험이 상수를 쓰게 한다 |

시험에서만 불리는 공개 함수(`available_date`, `check_forecast`, `check_universe`, `combine_inverse_vol`, `ic_summary`, `quintile_excess`,
`ic_permutation_null`, `assert_point_in_time`, `live_article_id`, `swing_skip_tag`, `lowvol_rank_ic`, `select_lowvol_portfolio`,
`lowvol_signal_panel`, `market_cap_asof`, `pead_rank_ic`, `recommend_holdings`)는 지우지 않는다. 여러 개가 `docs/PIPELINE.md` 의 공개 API 이고,
미머지 브랜치 `feature-combined-strategy` 와 형제 레포가 import 할 수 있다.

의존성:

```diff
 dependencies = [
     "pandas>=2.0",
+    "numpy>=1.24",            # src 30개 파일이 직접 import 한다 — pandas 경유에 기대지 않는다
@@
 [project.optional-dependencies]
+bo = ["optuna>=3"]           # validation/optimization.py:121 의 지연 import
```
선언된 의존성(`httpx`, `scipy`, `krx-quant-core`, `psycopg2-binary`, `matplotlib`, `lightgbm`)은 모두 실제로 쓰인다.

문서 드리프트(L14):
- `src/swing_it/__init__.py` docstring 이 없는 `viz/` 와 "screeners" 를 적는다.
- `docs/alpha-research.md` §5 트리에 `book/`·`pipeline/`·`news/` 가 없다. 린트 표는 (i) 에서 멈췄다.
- `docs/guide.md` §3 은 storage 를 "SELECT 전용"이라 적지만 실제 쓰기 경로가 두 곳 있다.
- `.gitignore` 주석이 없는 `scripts/make_figures.py` 를 가리킨다.

## 5. 패치 로드맵

| 순서 | 등급 | ID | 파일 | 결과 숫자 변화 | 담는 곳 |
|---|---|---|---|---|---|
| 1 | High | H1·H2 | `strategies/pead.py` | `sw-pead` 출력이 바뀐다(의도한 정정). 라이브러리 함수 `pead_backtest`·`staggered_backtest` 는 그대로 | PR `fix/audit-critical-high` |
| 2 | High | H3 | `news/judge.py` | 없음(경로만) | PR `fix/audit-critical-high` |
| 3 | Medium | M7, M10, M3, M6 | storage·fundamentals·labelset·riskmodel | 없음(오류 경로) | 다음 수정 PR |
| 4 | Medium | M2 | storage + price_adjust + judgments_db | 없음. 운영 DAG 쓰기 경로를 먼저 `readonly=False` 로 명시 | quant-airflow 확인 뒤 |
| 5 | Medium | M5 | scripts/check_pipeline_mutations.py | 없음 | 다음 수정 PR |
| 6 | Medium | M1, M8, M9 | storage·pead·hedge | **판정 숫자 변화 가능** | 재검증 사전등록과 함께 |
| 7 | Medium | M11~M15 | 성능 | 동치 확인 후 `perf(...)` 커밋, 메시지에 "결과 같음" | 성능 PR |
| 8 | Medium | M4 | news/labelset.py | 없음(호출 방식) | 뉴스 판정 PR |
| 9 | Low | L1~L15 | 여러 곳 | 없음 | 정리 PR |

## 6. 확인했고 문제없던 것

- **뉴스 판정 (`news/judge.py`)**
  - 모델이 `claude-haiku-5-5` 로 고정되어 있다(`check_model`, `main` 에서 강제).
  - `system` 을 `cache_control: ephemeral` 블록으로 보낸다. `thinking` 은 꺼져 있고 `temperature` 는 보내지 않는다.
  - 배치 생성은 재시도하지 않고, 예산 가드가 있다.
  - 원장(DB)을 파일보다 먼저 쓴다.
- **판정 원장 (`news/judgments_db.py`)**: 성공 행을 덮어쓰지 않는다. 실패하면 롤백한다. 보관된 judge 는 거부한다.
- **생존편향 가드**: `read_prices`·`read_supply_demand`·`read_investor_trend`·`read_research_reports` 의 폐지 종목 포함 검사가 조회 구간으로 한정되어 있다.
- **실적 as-of (`features/earnings_asof.py`)**
  - 첫 사용일 = max(avail_date, 첫 정기 `rcept_dt`) **다음** 거래일이다(`searchsorted(side="right")`).
  - 정정본은 다음 거래일부터 쓴다.
- **검증 창**
  - `validation/ic.py` 의 라벨 창 C[t+1+h]/C[t+1] 이 맞다.
  - `fold_ic` purge(`days <= fold_start-(h+2)`)가 맞다.
  - `book/seam.py` 의 사건 창(`d⁻ < date ≤ d`)이 맞다.
- **trade_value 단위**: `book/*`(×1e6), `RANK_BAND_ADV_FLOOR` 20000 = 200억, lowvol 5000 = 50억, `sw-pead` 도움말이 모두 백만원 단위와 맞다. `price_adjust` 의 `flu_rt` /1e4 도 맞다.
- **선행 정보 방지 헬퍼**: `rolling_beta` 는 `shift(1)` 을 쓰고, `apply_switch` 는 국면을 지연시킨다. `trailing_adv`·`trailing_vol` 은 문서대로 당일을 포함·제외한다.
- **공유 상태**: 가변 기본 인자가 없다. `price_arrays` 는 배열을 복사하고, `Ctx.vol` 은 쓰기 금지다. fork 풀은 initializer 로 입력을 받는다.
- **src → research import**: 없다(린트 (a)).

## 부록 A — 파일별 심층 리뷰(`docs/code_reviews/`)에서 추가로 나온 High

이 감사를 마친 뒤 파일별 심층 리뷰에서 High 가 더 나왔다. 아래 다섯 건은 모두 크기를 아직 재지 않았다("확인 필요").
1~3 은 고치면 게이트를 통과한 PEAD 판정 숫자가 바뀔 수 있다. GUARDRAILS 에 따라 코드 수정 PR 이 아니라
**사전등록한 재검증**(진입 지연·청산 NaN 처리·as-of 규칙을 바꾼 결과를 원래 결과와 나란히 보고)으로 다룬다.
그래서 `fix/audit-critical-high` 의 범위(위 H1~H3)에 넣지 않았다.

| # | 위치 | 내용 | 처리 경로 |
|---|---|---|---|
| A1 | krx-quant-core `backtest/crosssectional.py:213` (`swing_it.engine.sim_crosssectional` 재수출) | `staggered_tranche_backtest` 가 신호일 t 종가에 진입한다. PEAD 신호는 `avail_date ≤ t` 라 당일 공시를 같은 종가에 산다. `rank_tilt_backtest` 는 t+1 진입 | core 에 `entry_lag` 인자(기본 0 = 발표 수치 보존) → 지연 1 재검증 |
| A2 | krx-quant-core `backtest/crosssectional.py:90-91, 274-275` | `rank_tilt_backtest`·`rank_ic` 의 결성 시점 적격 조건이 청산일 종가 존재를 요구 — 보유 중 폐지 종목을 미리 뺀다 | `delisting_exit` 같은 플래그 → 재검증 |
| A3 | `src/swing_it/strategies/pead.py:294-316`, `features/fundamentals.py:290-292` | `sw-pead`·`combined_signal` 이 `avail_date` 단일 시간축 — 정기보고서 접수일 규칙(`features/earnings_asof.py`) 미적용 | `yoy_strict_wide` 경로로 재검증 |
| A4 | `src/swing_it/strategies/pead.py:318-334` | `sw-pead --staggered` 출력이 무비용인데 표시가 없다 | 출력 라벨 또는 회전율 × 편도 비용 사후 차감 |
| A5 | `scripts/check_guardrails.py:143, 225, 272, 975` | 규칙 (d)(f)(g)(h)에 위반 주입 시험이 없다(GUARDRAILS §4.5) | `tests/test_check_guardrails.py` 에 규칙별 주입·거짓 양성 시험 |
