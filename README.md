<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/wordmark-dark.svg">
  <img alt="swing-it" src="docs/images/brand/wordmark-light.svg" width="176" height="52">
</picture>

# swing-it

**한국 주식(KOSPI·KOSDAQ) 알파 가설을 무작위 대조군 기준으로 심사하는 통계적 검증 프레임워크.**

산출물은 전략이 아니라 판정문입니다. 섹터 수급 관측은 [`sector-flow`](https://github.com/younghwan91/sector-flow), 스윙·미너비니·GA 연구는 [`feature-combined-strategy`](https://github.com/younghwan91/swing-it/tree/feature-combined-strategy) 브랜치에서 관리합니다.

[![CI](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml/badge.svg)](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

[가이드](docs/guide.md) · [알파 연구](docs/alpha-research.md) · [가드레일](docs/GUARDRAILS.md) · [English](README.en.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="진입 시점을 무작위로 섞은 전략 5,000개 중 55%가 6폴드 중 5폴드 양수를 통과합니다. 판별 기준은 폴드 수가 아니라 무작위 대조군의 95백분위 초과 여부입니다." src="docs/images/hero-light.png" width="100%">
</picture>

<p align="center"><sub>진입 시점을 무작위로 섞은 전략 5,000개 중 55%가 6폴드 중 5폴드 양수를 통과합니다. 폴드 수가 아니라 무작위 대조군의 95백분위를 기준으로 삼습니다.</sub></p>

## 핵심 결과

심사한 알파 가설 6개 중 상대 초과수익 판정을 유지한 것은 PEAD 하나이고, 나머지 알파 가설 5건과 위험 오버레이 1건은 모두 기각했습니다. 기각도 통과와 같은 형식의 판정문으로 남깁니다.

- **통과(상대 초과) — PEAD(실적 드리프트).** 적격 유니버스 대비 초과수익(원 베이스라인 약 +8%p/년, 비용 후 Sharpe 0.65)이 상장폐지 복원(Sharpe 1.20 → 1.49)과 `RV-1` 규약 정정(진입 1일 지연·상폐 청산·정기보고서 접수일 반영, 2배 비용 t = 2.61) 뒤에도 유지됩니다. 동일가중 유니버스 대비 상대 초과이며, 집중형·개별 트레이드 게이트는 지지되지 않았습니다. [생존편향 판정](research/logs/survivorship_bias/VERDICT.md) · [재검증 RV-1](research/logs/pead_reverify/RESULTS.md)
- **기각 — 미너비니식 돌파.** 포트폴리오 성과는 레버리지·복리 효과였고, 개별 트레이드 기대값 −0.029R은 무작위 대조군(+0.078R) 아래입니다. [판정](research/logs/minervini_prop/VERDICT.md)
- **기각 — 눌림목 평균회귀.** 가설의 전제인 고승률이 성립하지 않았고(35%), 기대값 −0.329R로 무작위 대조군(−0.267R)보다 낮습니다. [판정](research/logs/pullback_prop/VERDICT.md)
- **기각 — 기관 수급 가속.** 거래대금 기준(v2)은 기각됐고(+0.028R, 상위 5건 편중 125%), 시총 기준 v1의 2026-08 NO-GO(+0.005R)는 11개 리밸 위상 중 최선치였습니다. `as-of` 시총 재실행(`IFA-2`)은 2017년 커버리지 부족(66.7%)으로 VOID 처리했으나 11개 위상 전부 음수(−0.195 ~ −0.025R)였습니다. [판정](research/logs/inst_flow_accel/VERDICT.md)
- **기각 — 국면 오프스위치(200일선).** `RV-1` 재검증에서 기존 인용(배포형 헤지 북 Sharpe 0.85, MDD +0.3%p 개선)은 철회됐고(격자 시작점별 Sharpe 0.52–0.89), 전 조합에서 MDD가 오히려 악화해(−1.88 ~ −2.73%p, 회전 널 12–31퍼센타일) NO-GO를 유지했습니다. [판정](research/logs/regime_switch/VERDICT.md)

개미 투매 역발상·실적 서프라이즈 집중 등 나머지 기각과 근거 숫자는 [판정 기록](docs/alpha-research.md#3-판정-기록)에 있습니다.

## Quick start

```bash
git clone https://github.com/younghwan91/swing-it && cd swing-it
uv run python research/experiments/prop_gate.py   # 심사 배터리 + 무작위 대조군 — DB·API 키 없이 1초
```

실행하면 진입 시점을 무작위로 섞은 전략 50개 중 46%가 6폴드 중 5폴드 양수를 통과하는 결과를 바로 확인합니다.

> **데이터 수집은 이 저장소에 없습니다.** DART·키움·KRX·네이버 커넥터와 TimescaleDB 적재는 [quant-airflow](https://github.com/younghwan91/quant-airflow)가 맡고, 이 저장소는 그 DB를 읽기만 합니다.

## 무엇을 하나

| 명령 | 하는 일 | DB |
|---|---|---|
| `sw-pead` | 게이트를 통과한 알파의 재현 백테스트를 실행합니다 | 읽기 전용 |
| `research/` + `swing_it.validation`·`diagnostics` | 알파 가설을 개별 트레이드 분포로 심사해 판정문과 시행 원장을 남깁니다 | 읽기 전용(배터리 자체는 불필요) |
| `python -m swing_it.pipeline status` | 연구마다 11단계 중 어디까지 왔는지 원장에서 읽어 보여 줍니다 | 불필요 |

## 왜 이렇게 만들었나

- **진입 시점을 섞어도 6폴드 중 5폴드를 절반가량 통과합니다.** 평균이 양수(+0.09R)인 합성 표본에서 시점만 섞은 전략 5,000개 중 55%가 그 기준을 넘습니다(`scripts/make_hero.py`로 재현). 평균까지 0인 순수 노이즈는 10%입니다. 폴드 수는 진입 신호의 증거가 되지 못합니다.
- **무작위 대조군의 95백분위를 넘어야 통과합니다.** 무작위 음성대조·purge/embargo·Deflated Sharpe를 공용 하네스에 고정했고, 이를 건너뛰면 CI 린트가 빌드를 멈춥니다.
- **기각도 통과와 같은 산출물입니다.** 모든 가설은 근거 숫자와 함께 `research/logs/*/VERDICT.md`에 남습니다. 지금까지 알파 가설 6건 중 상대 초과 판정을 유지한 것은 PEAD 하나뿐입니다.

게이트 8개 관문, 11단계 파이프라인, 저장소 구조, 환경 변수와 `sw-pead` 인자, 개발 명령은 [가이드](docs/guide.md)에서 자세히 볼 수 있습니다. 모듈 사이의 데이터 흐름과 DB·외부 API 명세는 [ARCHITECTURE.md](ARCHITECTURE.md)에 있습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/guide.md`](docs/guide.md) | 알파 심사 프레임워크 · 저장소 구조 · 설정 · 개발 및 테스트 명령 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 데이터 흐름 · 모듈 의존 그래프 · DB·환경 변수·외부 API 명세 |
| [`AUDIT_MASTER.md`](AUDIT_MASTER.md) | 정적 코드 감사 결과와 등급별 패치 로드맵 |
| [`ROADMAP.md`](ROADMAP.md) | 감사 뒤 남은 작업의 우선순위·이슈 목록과 아키텍처 확장 계획 |
| [`AGENTS.md`](AGENTS.md) | 코딩 에이전트 작업 지침 (`CLAUDE.md`는 이 파일을 불러오는 한 줄) |
| [`docs/alpha-research.md`](docs/alpha-research.md) | 판정 기록 전문 · 게이트의 구조 · 엣지의 해부 · 가드레일 린트 · 데이터 스키마 |
| [`docs/GUARDRAILS.md`](docs/GUARDRAILS.md) | 연구 규율 원본 — 사전등록 템플릿·완료 정의 |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | 11단계 — 단계별 함수, 게이트 규칙, 새 연구를 더하는 법, 막지 못하는 것 |
| [`docs/execution/DESIGN.md`](docs/execution/DESIGN.md) | 주문 실행 설계(미구현) |
| [`docs/pead-strategy.md`](docs/pead-strategy.md) | 게이트를 통과한 유일한 알파 (재현 CLI `sw-pead`) |
| `research/logs/*/VERDICT.md` | 가설별 판정문 전문. 기각도 통과와 같은 형식으로 남습니다 |

## 같은 저자의 도구

- [kiwoom-client](https://github.com/younghwan91/kiwoom-client) — 키움 REST API 파이썬 클라이언트(MCP 서버 포함)
- [fin-checkup](https://github.com/younghwan91/fin-checkup) — DART 공시로 계산한 상장사 재무 신호등(측정값만, 투자 권유 아님)
- [krx-quant-core](https://github.com/younghwan91/krx-quant-core) — 이 저장소가 쓰는 KRX 퀀트 공용 코어(비용·리스크·포트폴리오)
- [portfolio-research](https://github.com/younghwan91/portfolio-research) — 미국 주식 팩터 연구, 탐색 비용을 스스로 물리고 기각도 공개

## 기여 및 문의

- **만든 사람**: 채영환 (Younghwan Chae) · [GitHub](https://github.com/younghwan91) · [LinkedIn](https://www.linkedin.com/in/younghwan-chae/)
- **퀀트 스택**: 전체 오픈소스 퀀트 스택은 [프로필](https://github.com/younghwan91)에서 볼 수 있습니다.
- **이슈 및 제안**: 버그 제보, 질문, 기능 제안은 [GitHub Issues](https://github.com/younghwan91/swing-it/issues)에 남겨 주세요.

## 라이선스

MIT — [LICENSE](LICENSE).
