# `src/swing_it/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 13줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it` 패키지 루트다. 패키지 docstring(`__init__.py:1-9`)과 `__version__ = "0.1.0"`(`:13`)만 있다. 아무것도 re-export 하지 않는다.
docstring 은 데이터 수집이 quant-airflow `collectors/` 에 있고 이 레포에는 없다고 적는다(`:3`).

운영 결합: quant-airflow DAG 가 `python -m swing_it.price_adjust --rebuild-db` 를 라이브 마운트 경로에서 실행하면 하위 모듈보다 이 파일이 먼저 실행된다.
그래서 이 파일의 import 도 `price_adjust.py:76-77` 의 "numpy·pandas 밖 import 금지" 제약을 사실상 따른다. 지금은 `from __future__ import annotations` 뿐이라 안전하다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| `__version__` | 상수 str | `"0.1.0"` | — | 13 |

비공개 헬퍼 없음.

## 3. 데이터 흐름

입력·출력·부수효과 없음. 모든 `swing_it.*` import 의 첫 단계로 실행될 뿐이다.

```
import swing_it.<sub>  ─►  swing_it/__init__.py (docstring, __version__)  ─►  swing_it/<sub>.py
```

## 4. 의존 관계

- import: `__future__.annotations` 만(`:11`).
- 쓰는 곳: 모든 `swing_it.*` import(src·scripts·research·tests 전반)가 이 파일을 실행한다. 패키지 자체를 이름으로 import 하는 곳은 `tests/golden/make_pead_o_replay.py:39,45`(`swing_it.__file__` 로 작업 트리 확인) 하나다.
  `swing_it.__version__` 을 읽는 코드는 없다(grep `swing_it.__`).

## 5. 함수별 심층 리뷰

함수가 없다. 문서 정확성만 본다.

- docstring 의 레이어 목록(`:4-8`)은 `storage`·`strategies/`·`features/`·`viz/` 넷이다. 현재 `src/swing_it/` 에는 `viz/` 가 **없고**,
  `book/`·`diagnostics/`·`engine/`·`news/`·`pipeline/`·`validation/`·`price_adjust.py`·`core_layers.py` 가 빠져 있다(`ls src/swing_it`).
  `storage` 설명도 "read-side schema helpers (connect, market_cap_asof)"(`:5`)로, 실제로는 가격·실적·수급 정문과 유일한 쓰기 경로(`upsert_daily_bars_adjusted`)를 가진 모듈이다(#I1).
- `__version__` 은 `pyproject.toml:7` `version = "0.1.0"` 과 같은 값을 손으로 중복한다. 쓰는 곳이 없어 불일치해도 영향은 없다(#I2).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| I1 | Info | `src/swing_it/__init__.py:4-8` | 레이어 목록이 낡았다 — 없는 `viz/` 를 적고, `book`·`pipeline`·`validation`·`engine`·`news`·`diagnostics`·`price_adjust`·`core_layers` 를 빠뜨렸다. | 현재 디렉터리에 맞춰 고치거나 `docs/guide.md` 로 링크만 둔다. |
| I2 | Info | `src/swing_it/__init__.py:13`; `pyproject.toml:7` | 버전 문자열을 두 곳에 손으로 둔다. | `importlib.metadata.version("swing-it")` 또는 삭제(사용처 없음). |

## 7. 테스트 커버리지

이 파일을 직접 시험하는 테스트는 없다. 모든 테스트가 패키지를 import 하므로 문법·import 오류는 간접적으로 잡힌다.
운영 경로의 import 제약(`price_adjust.py:76-77`)을 이 파일에 대해 검사하는 테스트는 없다(`tests/test_price_adjust.py:359-371` 은 `price_adjust.py` 만 본다).
