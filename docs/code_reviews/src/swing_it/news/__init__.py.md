# `src/swing_it/news/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 13줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할
`swing_it.news` 패키지 표식이다. 코드는 없고 모듈 docstring(1~13줄)만 있다. docstring 은 패키지의 출처와 구성을 적는다.

- 출처: 2026-10-08 daytrade-it 연구 브랜치 `research/news-persistence-judge` 에서 이식했고, swing-it 이 자기 판정을 소유한다(3줄).
- 구성 목록(5~10줄): `prompt`(운영 v2 프롬프트 사본·파서·입력 해시), `prefilter`(결정론 필터), `sweep`(쌍 키·유니버스·순회 재현), `pairs`(DB → 쌍 파일, CLI), `judge`(Message Batches 판정기, CLI), `labelset`(의미 정답지·프롬프트 변형 채점, CLI).
- 데이터 위치: 쌍 파일·판정 캐시·정답지는 `data/eval/`(gitignore)에 둔다. 이 패키지에는 수익 데이터가 없다(12줄).

## 2. 공개 API
| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| (없음) | — | `__all__` 도, 다시 내보내는 이름도 없다 | — | — |

비공개 헬퍼: 없음.

## 3. 데이터 흐름
- 입력: 없음.
- 처리: 없음. import 해도 하위 모듈을 불러오지 않는다. 하위 모듈은 `swing_it.news.<모듈>` 로 직접 import 한다.
- 출력: 없음. 부수효과도 없다.

```
import swing_it.news  ──>  (docstring 만 로드, 하위 모듈 미로드)
```

## 4. 의존 관계
- import 하는 것: 없음.
- 이 패키지를 이름으로 import 하는 곳: `tests/test_news_labelset.py:5` (`from swing_it.news import labelset`) 1곳이다. 나머지 호출자는 모두 `swing_it.news.<모듈>` 을 직접 import 한다(src 의 news 하위 모듈 상호 import, `research/experiments/news_persistence_swing.py:40`, tests 의 `test_news_*.py` 9개).

## 5. 함수별 심층 리뷰
함수·클래스가 없다. 확인할 것은 docstring 이 실제 패키지와 맞는지다.

- 패키지 디렉터리에 실제로 있는 모듈: `import_legacy`, `judge`, `judgments_db`, `labelset`, `pairs`, `prefilter`, `prompt`, `sweep`.
- docstring 목록에는 `judgments_db` 와 `import_legacy` 가 없다. `judgments_db` 는 `judge.py` docstring(17~21줄)이 "판정의 정본" 이라 부르는 DB 원장 창구이고, `import_legacy` 는 `python -m swing_it.news.import_legacy` 로 도는 CLI 다(`import_legacy.py:3`).
- "데이터(쌍 파일·판정 캐시·정답지)는 `data/eval/`" 라는 12줄 문장은 2026-10-09 이후 판정 정본이 quant-airflow `article_judgments` 표라는 사실(`judge.py:17`)을 반영하지 않는다. JSONL 은 이제 작업 상태다.

## 6. 발견 사항 요약
| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/news/__init__.py:5-10` | 모듈 목록에 `judgments_db`(판정 원장 창구)와 `import_legacy`(CLI)가 빠졌다. | 두 줄을 더한다. |
| 2 | Info | `src/swing_it/news/__init__.py:12` | 판정 캐시를 `data/eval/` 에 둔다고만 적었다. 정본은 DB 원장 `article_judgments` 이고 JSONL 은 작업 상태다(`judge.py:17-21`). | "판정 정본은 DB 원장(`judgments_db`)" 을 한 줄 덧붙인다. |

## 7. 테스트 커버리지
이 파일을 직접 시험하는 테스트는 없다. 시험할 코드도 없다. `tests/test_news_labelset.py:5` 가 패키지 import 가 깨지지 않는지를 부수적으로 확인한다.
