# `src/swing_it/features/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 7줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.features` 패키지 표지다. 코드는 없고 독스트링(1~7줄)만 있다. 독스트링은 이 패키지를 "신호 원재료 — 순수
DataFrame in/out 피처 계산"으로 정의하고(1줄), 세 모듈을 소개한다.

- `fundamentals` — 실적 YoY·정정공시 bitemporal 선택, PEAD 신호의 소스(3줄).
- `universe` — PIT 소형·중형주 유니버스 구성기, "현재 휴면"(4줄).
- `volatility` — 직전 60일 실현변동성, 저변동 팩터 원재료(5줄).

6줄은 "수급·신용·공매도·섹터 피처는 그것을 쓰던 스크리너와 함께 2026-08-16 에 삭제했다"고 적는다.

## 2. 공개 API

없다. `__all__` 도 없고 하위 모듈을 import 하지 않는다. 사용자는 항상 `swing_it.features.<모듈>` 전체 경로로 import 한다.

## 3. 데이터 흐름

- 입력: 없음.
- 처리: 없음. `import swing_it.features` 는 하위 모듈을 로드하지 않는다(부수효과 없음).
- 출력: 없음.

```
import swing_it.features  ──>  (빈 패키지 네임스페이스)
import swing_it.features.<mod>  ──>  각 모듈이 독립 로드
```

## 4. 의존 관계

- import 하는 것: 없음.
- 이 패키지를 쓰는 곳: `from swing_it.features import …`·`import swing_it.features` 형태는 repo 전체(src·scripts·examples·tests·research)
  grep 에서 0건이다. 하위 모듈 import 는 각 모듈 리뷰 문서에 있다(예: `features.fundamentals` 29건, `features.universe` 12건,
  `features.earnings_asof` 12건).

## 5. 함수별 심층 리뷰

함수가 없다. 독스트링 내용만 검토한다.

### 독스트링 정합성
- 실제 패키지에는 8개 파일이 있다: `__init__`·`catalysts`·`earnings_asof`·`flows`·`fundamentals`·`technical`·`universe`·`volatility`.
  독스트링은 그중 3개만 언급한다.
- 6줄 "수급 … 피처는 … 삭제했다"는 지금 `flows.py`(수급 패널, 커밋 33d05e7·2026-10-08 추가 — `flows.py:3` "2026-08-16 에 옛 flow 모듈이 지워진 뒤 처음
  다시 두는 수급 피처")와 어긋난다.
- 4줄 "`universe` 는 … 현재 휴면"은 `smallmid_universe` 에만 맞다. 같은 모듈의 `rank_band_eligible` 은 파이프라인 1단계 함수로
  `book/rank.py:9`·`book/parity.py:15`·`book/accounting.py:15`·`validation/ic.py:16` 에서 쓰인다(`universe.py:26-28` 이 스스로 그렇게 적는다).
- 3줄은 `fundamentals` 를 PEAD 신호의 소스로 소개하지만, 실적 as-of 정문은 이제 `earnings_asof.py`(`load_yoy_strict`)다
  (`pipeline/stages.py:64`, `scripts/check_guardrails.py:156`).

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Low | `src/swing_it/features/__init__.py:3-6` | 패키지 안내가 낡았다. `catalysts`·`earnings_asof`·`flows`·`technical` 이 빠졌고, "수급 피처 삭제"는 `flows.py` 재도입과 어긋나며, `universe` 전체를 휴면으로 적는다. 실적 as-of 정문이 `earnings_asof` 라는 사실도 없다. | 모듈 목록을 현재 8개로 고치고, PEAD 신호 정문을 `earnings_asof.load_yoy_strict` 로 적는다. `universe` 는 휴면인 것(`smallmid_universe`)과 쓰이는 것(`rank_band_eligible`)을 나눠 적는다. |

## 7. 테스트 커버리지

직접 시험하는 테스트는 없다. 코드가 없으므로 필요도 없다. 하위 모듈 import 는 각 모듈 테스트(`tests/test_fundamentals.py`,
`tests/test_swing_features.py` 등)와 `tests/test_research_imports.py` 의 연구 코드 import 검사에서 간접적으로 확인된다.
