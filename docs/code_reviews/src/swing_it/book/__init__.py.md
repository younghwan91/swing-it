# `src/swing_it/book/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 13줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.book` 패키지의 안내문이다. 코드는 없고 모듈 docstring 하나뿐이다(1~13행).

- 패키지가 맡는 일: "월간 리밸런스 북 — 트랜치 순위 북(R)과 최적화 북(O)의 회계. 7·8·9단계의 실제 구현이다"(1행). 단계 번호는 `docs/PIPELINE.md` 표(16~19행)의 6~9단계와 맞물린다.
- 출처: PEAD 단계 B 러너 `research/experiments/pead_optimizer_b.py` 에서 옮겼고, 옮긴 뒤에도 `B.json` 을 1e-10 안에서 재현한다고 적는다(3~4행). 그 근거 시험은 `tests/real_db/test_b_json_reproduction.py` 의 `test_promoted_code_reproduces_b_json`(168행)이다.
- 모듈 지도(6~10행): `spec`·`context`·`rank`·`optimized`·`costs`·`risk`·`accounting`·`metrics`·`nulls`·`parity`. `seam`·`riskmodel`·`pool` 은 이 지도에 없다(Info).
- "판정은 없다. 바는 연구마다 사전등록하고 러너에 둔다"(12행) — 패키지는 숫자만 내고 합격 판정은 러너 몫이라는 경계를 선언한다.

## 2. 공개 API

| 이름 | 종류 | 시그니처(인자: 타입) → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| (없음) | — | — | — | — |

`__all__` 도 재수출도 없다. `import swing_it.book` 만으로는 하위 모듈이 로드되지 않는다. 호출자는 모두 `swing_it.book.<모듈>` 을 직접 import 한다.

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: 없음.
- 처리: 없음. 패키지 import 는 부수효과가 없다. core 의 미배포 레이어(최적화기·충격비용)도 여기서 끌어오지 않는다. 그 성질은 `tests/test_pipeline_checks.py:225-228` 의 `test_book_modules_import_on_the_default_pin` 이 하위 모듈마다 확인한다.
- 출력: 없음.

```
import swing_it.book            (부수효과 없음)
   └─> 호출자가 swing_it.book.<accounting|costs|...> 를 직접 import
```

## 4. 의존 관계

- import 하는 것: 없음.
- 쓰는 곳: 패키지 자체를 `from swing_it.book import <모듈>` 꼴로 부르는 곳이 있다.
  - `research/experiments/pead_optimizer_b.py:40-41` (`metrics`, `nulls`)
  - `research/experiments/pead_optimizer_po3.py:54` (`riskmodel`)
  - `tests/test_book_units.py:357,377,397` (`costs`, `nulls`)
  - `tests/test_pipeline_checks.py:261` (`costs`)
  - `src/swing_it/pipeline/__init__.py:3` 은 docstring 에서 이 패키지를 실제 구현 위치로 가리킨다.

## 5. 함수별 심층 리뷰

함수가 없다. docstring 내용만 점검했다.

- 9행이 `accounting` 의 엔진을 ``simulate`` 로, `nulls` 를 "순열 널"로 적는다. 실제 이름과 맞다(`accounting.py:79`, `nulls.py:96`).
- 7행 "최적화 북(core 지연 import)" — `optimized.py:159` 가 `core_layer("krx_quant_core.portfolio.optimize")` 로 부를 때 import 한다. 맞다.
- 지도에 `seam`(6단계 이음매 가드), `riskmodel`(6단계 위험모델 빌드), `pool`(포크 풀)이 빠져 있다. `docs/PIPELINE.md:16` 은 `seam`·`riskmodel` 을 6단계 구현으로 적는다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/book/__init__.py:6-10` | 모듈 지도에 `seam`·`riskmodel`·`pool` 이 없다. 패키지 안내문만 보면 6단계 위험모델 빌드가 여기 있는지 알 수 없다. | 지도에 세 모듈을 한 줄씩 더한다. |

## 7. 테스트 커버리지

- `tests/test_pipeline_checks.py:225-228` — `accounting`~`spec` 12개 모듈이 기본 핀(krx-quant-core 0.7.0)에서 import 되는지 본다(`pool` 은 목록에 없다).
- 패키지 `__init__` 자체를 시험하는 것은 없다. 시험할 동작도 없다.
