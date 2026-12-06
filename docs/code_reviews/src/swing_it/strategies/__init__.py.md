# `src/swing_it/strategies/__init__.py` 코드 리뷰·데이터 흐름 명세

> 기준 커밋 `3cb8f1c` · 15줄 · 리뷰 대상 브랜치 main. 줄 번호는 이 커밋 기준이다.

## 1. 역할

`swing_it.strategies` 패키지의 표지다. 실행 코드는 없고 모듈 docstring(1–15행)만 있다. docstring 이 선언하는 내용은 셋이다.

- 이 패키지는 "전략 모음"이 아니다. 심사를 통과한 유일한 가설(PEAD)의 DataFrame 수준 어댑터만 남았고, 회계는 전부 `swing_it.engine` 에 있다(1–4행).
- 스크리너·ML·차트 전략(accumulation·backtest·supply_wave·multi_signal·graph_flow·ensemble_signal)은 2026-08-16 에 삭제됐다. 생존자 유니버스와 분할 미조정 종가로 돌아 저장소 규율을 어겼기 때문이다(5–7행).
- `lowvol`·`combo`·`hedge` 는 scalp-it 에서 옮긴 **후보** 어댑터다. 정식 게이트 배터리(`research/experiments/*_gate.py` + `prop_gate`)로는 아직 재심사되지 않았다(9–14행).

## 2. 공개 API

| 이름 | 종류 | 시그니처 → 반환 | 예외 | 정의 줄 |
|---|---|---|---|---|
| (없음) | — | 패키지 수준에서 다시 내보내는 이름이 없다. `__all__` 도 없다. | — | — |

비공개 헬퍼: 없음.

## 3. 데이터 흐름

- 입력: 없음.
- 처리: 없음. `import swing_it.strategies` 는 하위 모듈을 불러오지 않는다.
- 출력: 없음. 부수효과 없음.

```
import swing_it.strategies  ──▶ (docstring 만) ──▶ 하위 모듈은 호출자가 직접 import
                                 pead · regime · hedge · lowvol · combo
```

## 4. 의존 관계

- import: 없음.
- 이 패키지를 쓰는 곳(하위 모듈 직접 import, grep 결과): `tests/test_pead.py:8`, `tests/test_parity_pead.py:25`, `tests/test_lowvol.py:8`, `tests/test_hedge.py:8`, `tests/test_combo.py:8`, `tests/test_regime.py:10`, `tests/test_engine_panels.py:21`, `research/experiments/regime_switch.py:29-36`, `research/experiments/pead_refinement.py:47`, `research/experiments/survivorship_bias_gate.py:39`, `research/signals/contrarian_retail.py:168`, `pyproject.toml:44`(`sw-pead` 진입점). 패키지 자체(`from swing_it.strategies import …`)를 import 하는 곳은 없다.

## 5. 함수별 심층 리뷰

함수·클래스가 없다. docstring 의 사실 주장만 확인했다.

- "회계 자체는 전부 `swing_it.engine` 에 있다"(4행): `pead.py`·`lowvol.py` 는 `engine.panels`·`engine.sim_crosssectional` 에 위임하고, `combo.py` 는 `engine.metrics` 를 쓴다. `regime.py`·`hedge.py` 는 자체 산술(스위치 비용, 합성 인버스)을 갖는다. 이는 "엔진 회계"가 아닌 오버레이 산술이라 주장과 충돌하지는 않는다.
- docstring 이 `regime` 모듈을 언급하지 않는다. `regime.py` 는 존재하고(`research/experiments/regime_switch.py` 가 쓴다) 후보 목록(9행)에도, 알파 목록에도 없다.

## 6. 발견 사항 요약

| # | 심각도 | `path:line` | 내용 | 제안 |
|---|---|---|---|---|
| 1 | Info | `src/swing_it/strategies/__init__.py:9-14` | 후보 어댑터 목록에 `regime`(국면 오프스위치 오버레이)이 빠져 있다. 패키지 안내만 보는 독자는 이 모듈의 지위를 알 수 없다. | 9행 목록에 "`regime`(위험 오버레이, 알파 아님)"을 덧붙인다. |

## 7. 테스트 커버리지

패키지 `__init__` 을 직접 시험하는 테스트는 없다(실행 코드가 없으니 필요도 없다). 하위 모듈 테스트는 각 모듈 리뷰의 7장을 본다.
