# `src/swing_it/news/prefilter.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 207줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

LLM 판정 **전에** (기사, 종목) 쌍 중 판정할 가치가 없는 것을 결정론적으로 빼는 필터다. 돈(API 토큰)을 쓰기 전에 거른다(`prefilter.py:1`).

- 출처: daytrade-it `src/daytrade_it/application/news/mention_prefilter.py` (브랜치 `research/news-persistence-judge` @ ba0662a)의 3규칙 + 스윙 전용 태그.
  태그 목록·정규식·판정 순서는 그대로이고, 바뀐 것은 **스위치를 환경변수 대신 `PairFilter` 명시 파라미터로 받는 것** 하나다(`prefilter.py:3-10`).
  이유: swing-it 엔 운영 데몬이 없고, 바꾼 내용이 코드·커맨드라인에 남게 하려는 것.
- `STAGE1 = PairFilter()` 가 스윙 2호 1단계 쌍 파일을 만든 조합이다(`prefilter.py:11-15`). 옛 경로 670,463쌍 → 637,343쌍, 2026-10-08 재확인으로 일치.
- 규칙(제목과 팬아웃만 읽는다 — 본문은 운영 전문과 아카이브 약 100자 요약이 달라 두 세계에서 다른 쌍을 거르게 되므로, `prefilter.py:28-29`):
  1. roundup 태그(시황·표 칼럼) — BUY 비율 ≤0.22%(기준 17.30%, 97,721쌍).
  2. 팬아웃 > 11 — 1종목 기사 BUY 41.3%, 20종목 초과 0.07%.
  3. 지수 시황 — 제목에 코스피/코스닥 + 팬아웃 ≥ 5.
  4. 스윙 전용 태그 14종 — 2026-03~09 Haiku 4.5 판정 115,197쌍에서 사건 비율 ≤1%·n≥50(`prefilter.py:24-26`).
- `STAGE1` 주석(`prefilter.py:127`): "바꾸면 새 쌍 집합이다(사전등록 수정 2)". 즉 이 기본값은 사전등록에 묶인 상수다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `ROUNDUP_TAGS` | 상수 | `frozenset[str]` 14개 | — | 40-57 |
| `DATED_ROUNDUP_RE` | 상수(정규식) | `^\d{4}(?:마감체크\|개장체크\|주요일정\|장마감\|마감\|개장)$` | — | 60 |
| `BRACKET_RE` | 상수(정규식) | 맨 앞 괄호 태그 `[ ( （ 【` … `] ) ） 】`, 1~24자 | — | 64 |
| `FANOUT_MAX` | 상수 | `11` | — | 67 |
| `INDEX_TOKENS` | 상수 | `frozenset({"코스피", "코스닥"})` | — | 70 |
| `INDEX_FANOUT_MIN` | 상수 | `5` | — | 73 |
| `SWING_SKIP_TAGS` | 상수 | `frozenset[str]` 14개 | — | 77-94 |
| `PairFilter` | frozen dataclass | `roundup: bool=True, fanout_max: int=11, index_fanout_min: int=5, swing_tags: bool=True, swing_tag_set: frozenset[str]=SWING_SKIP_TAGS`; `describe() → dict` | — | 97-124 |
| `STAGE1` | 상수 | `PairFilter()` | — | 128 |
| `NO_FILTER` | 상수 | `PairFilter(roundup=False, fanout_max=0, index_fanout_min=0, swing_tags=False)` | — | 130 |
| `bracket_tag` | 함수 | `(title: str\|None) → str\|None` | — | 133-136 |
| `roundup_tag` | 함수 | `(title: str\|None) → str\|None` | — | 139-144 |
| `index_token` | 함수 | `(title: str\|None, related_count: int\|None, floor: int) → str\|None` | — | 147-155 |
| `swing_skip_tag` | 함수 | `(title: str\|None, tags: frozenset[str]=SWING_SKIP_TAGS) → str\|None` | — | 158-164 |
| `skip_reason` | 함수 | `(title: str\|None, related_count: int\|None, cfg: PairFilter=STAGE1) → str\|None` | — | 167-182 |
| `keep_pair` | 함수 | `(title, related_count, cfg=STAGE1) → bool` | — | 185-187 |
| `filter_from_args` | 함수 | `(args: argparse.Namespace) → PairFilter` | 속성 누락 시 `AttributeError` | 193-199 |
| `add_filter_args` | 함수 | `(ap: ArgumentParser) → None` | — | 202-207 |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- **입력**: 기사 제목 문자열(None 허용), 팬아웃 `related_count`(= 기사에 태그된 토스 피드 종목 수, `pairs.day_pairs` 의 `related_n`;
  판정기에서는 쌍 파일의 `related_n` — 없으면 None), 설정 `PairFilter`. CLI 인자 `--no-roundup`, `--fanout-max`, `--index-fanout-min`, `--no-swing-tags`.
- **처리** (`skip_reason`, `prefilter.py:174-182`, 좁은 규칙부터):
  1. `cfg.roundup` 이고 맨 앞 괄호 태그가 `ROUNDUP_TAGS` 또는 `DATED_ROUNDUP_RE` → `"roundup:<tag>"`.
  2. `cfg.fanout_max > 0` 이고 `related_count > fanout_max` → `"fanout:<n>"`.
  3. `index_fanout_min > 0`, `related_count >= floor` 이고 제목에 지수 토큰 → `"index:<token>:<n>"`.
  4. `cfg.swing_tags` 이고 괄호 태그가 `swing_tag_set` 에 있음 → `"swing:<tag>"`.
- **출력**: 사유 문자열 또는 None. `keep_pair` 는 bool. 부수효과 없음(I/O·시계·모델 호출 없음, `prefilter.py:29`).

```
title ──BRACKET_RE──> tag ─┬─ in ROUNDUP_TAGS / DATED_RE ──────────────> "roundup:<tag>"
related_n ─────────────────┼─ > fanout_max (>0) ────────────────────────> "fanout:<n>"
title + related_n ─────────┼─ ≥ index_fanout_min (>0) & 코스피/코스닥 ─> "index:<tok>:<n>"
tag ───────────────────────┴─ in swing_tag_set ─────────────────────────> "swing:<tag>"
                                                       (none) ───────────> None (판정)
```

## 4. 의존 관계

- import: 표준 `argparse, re, dataclasses`. 내부 import 없음.
- 이 파일을 쓰는 곳(grep `news.prefilter`):
  - `src/swing_it/news/pairs.py:48` — `STAGE1, PairFilter, add_filter_args, filter_from_args, skip_reason` (쌍 생성 단계 5).
  - `src/swing_it/news/judge.py:73` — `PairFilter, add_filter_args, filter_from_args, keep_pair`; 사용 `judge.py:391`(인자 타입), `:873`(`keep_pair(p.get("title"), p.get("related_n"), self.prefilter)`), `:1043`, `:1113`(`--prefilter` 일 때만 켬).
  - `tests/test_news_prefilter.py:13`, `tests/test_news_pairs.py:13`, `tests/test_news_judge.py:29`.
  - 총 5곳(코드 2, 테스트 3).

## 5. 함수별 심층 리뷰

### 태그 상수 (`prefilter.py:40-94`)
- 각 태그 옆 주석에 n 과 BUY/사건 비율이 있다. 측정 데이터는 daytrade-it 판정이며 이 레포에서 재현할 수 없다(근거는 docstring 인용뿐).
- `SWING_SKIP_TAGS` 의 근거 판정은 Haiku 4.5(2026-03~09)다. swing-it 은 2026-10-12 이후 Haiku 5.5 로 단일화했으므로(CLAUDE.md) 측정 모델과 현행 판정 모델이 다르다. 사전등록 상수라 바꾸지 않는 것이 맞고, 정보로만 적는다.

### `BRACKET_RE` / `bracket_tag` (`prefilter.py:64, 133-136`)
- 여는 괄호 4종과 닫는 괄호 4종을 **짝 검사 없이** 받는다 — `(표]`, `【표)` 도 태그 `표` 로 읽힌다. 원본 사본 그대로이며 실해는 낮다.
- 태그 내용은 닫는 괄호 문자를 포함할 수 없고 1~24자. 앞 공백 허용(`^\s*`), 태그 내부 앞뒤 공백은 `strip()`.
- `〔〕`, `<>`, `≪≫` 같은 다른 괄호는 인식하지 않는다(정보).
- None 제목은 `""` 로 처리 → None.

### `roundup_tag` (`prefilter.py:139-144`)
- 고정 집합 또는 4자리 날짜(MMDD) 접두 변형(`0519마감체크` 등). 정규식이 `^...$` 로 앵커돼 `0519마감체크 특집` 같은 확장은 안 잡힌다.

### `index_token` (`prefilter.py:147-155`)
- 부분 문자열 검사라 `코스피200`, `코스닥150`, `코스닥협회`, `코스피지수` 등도 잡힌다. 팬아웃 ≥ 5 조건과 같이 걸리므로 의도된 넓이다(측정 근거가 그 정의).
- `sorted(INDEX_TOKENS)` 로 결정론 순서 — 둘 다 있으면 `코스닥`(가나다 순 앞)이 사유가 된다.
- `floor <= 0` 또는 팬아웃 미상(None)이면 발동하지 않는다.

### `swing_skip_tag` (`prefilter.py:158-164`)
- 옛 함수 그대로: roundup 태그를 먼저 돌려주고, 아니면 스윙 태그. `PairFilter` 를 받지 않는다 — 1단계 동치 검증(`tests/test_news_prefilter.py:137-144`)용 참조 구현이다.

### `skip_reason` (`prefilter.py:167-182`)
- 순서: roundup → fanout → index → swing. 첫 사유만 돌려준다. `pairs.day_pairs` 는 `reason.split(":", 1)[0]` 으로 규칙 이름만 집계한다(`pairs.py:229`).
- `fanout_max` 음수(CLI `--fanout-max -1`)는 0 과 같이 규칙을 끈다. 검증 없이 조용히 받는다.
- `related_count=0`: fanout·index 모두 미발동.
- 규칙 2·3 은 `related_count` 를 **전체 피드 종목 수**로 받는다(쌍 생성기가 유니버스 밖 종목까지 센다). 판정기에서 쌍 파일에 `related_n` 이 없으면 None → 두 규칙 미발동.

### `PairFilter.describe` (`prefilter.py:116-124`)
- `swing_tag_set` 이 기본이면 `"default"`, 아니면 정렬 리스트 — 같은 키의 값 타입이 경우에 따라 다르다(로그·원장 소비자가 타입을 가정하면 깨질 수 있음, 정보).
- `pairs.main` 이 로그에 찍는다(`pairs.py:418`).

### `filter_from_args` / `add_filter_args` (`prefilter.py:193-207`)
- CLI 로는 `swing_tag_set` 을 바꿀 수 없다(코드로만). 기본값이 `STAGE1` 필드에서 오므로 STAGE1 과 CLI 기본이 갈라지지 않는다(`tests/test_news_prefilter.py:161-167` 가 왕복 확인).
- 판정기(`judge.py`)는 같은 인자 그룹을 쓰되 `--prefilter` 가 없으면 필터 전체를 끈다(`judge.py:1113`) — 쌍 생성기가 이미 걸렀기 때문(`judge.py:35-36`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/news/prefilter.py:176,205` | `--fanout-max` 음수를 받아 0 처럼 규칙을 끈다. 검증이 없다. | argparse 에서 `>= 0` 검증. |
| 2 | Info | `src/swing_it/news/prefilter.py:64` | 괄호 짝 검사 없음(`(표]` 도 태그). 원본 사본 그대로. | 사본 동일성 유지가 우선이면 그대로 두고 주석만. |
| 3 | Info | `src/swing_it/news/prefilter.py:123` | `describe()["swing_tag_set"]` 값 타입이 `"default"`(str) 또는 list. | 소비자가 타입을 가정하지 않게 문서화. |
| 4 | Info | `src/swing_it/news/prefilter.py:24-26,77-94` | 스윙 태그 측정 근거가 Haiku 4.5 판정이고 현행 판정은 Haiku 5.5. | 사전등록 상수라 유지, 새 필터 조합을 등록할 때 5.5 판정으로 재측정. |

## 7. 테스트 커버리지

`tests/test_news_prefilter.py` (167줄):
- `TestRoundupTag` (`:32-76`): 알려진 roundup 태그 매칭(날짜 변형 포함), 매매 가능한 제목 비매칭, 앞 공백·전각 괄호·None 허용.
- `TestStage1Defaults` (`:79-115`): 임계값, 팬아웃 11 유지/12 제외, 지수 규칙 5종목 경계, 팬아웃 None 이면 fanout·index 미발동, 규칙 순서, 실제 제외 사례·유지 사례.
- `TestSwingSkipTag` (`:118-144`): 스윙 태그 제외·유지, 옛 경로(운영 3규칙 → `swing_skip_tag`)와 STAGE1 의 동치(제목 7종 × 팬아웃 6종).
- `TestParameters` (`:147-167`): 규칙별 독립 끄기, `NO_FILTER`, CLI 왕복과 `describe()` 의 `"default"`.
- 간접: `tests/test_news_pairs.py:124-131` (STAGE1 사유 집계), `tests/test_news_judge.py` (`PairFilter` 를 판정기에 주입).

덮지 않는 경로: 짝이 안 맞는 괄호, 음수 `fanout_max`, 사용자 지정 `swing_tag_set` 의 `describe()` 리스트 출력, 두 지수 토큰이 모두 있는 제목의 사유 선택.
