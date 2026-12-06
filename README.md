<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/wordmark-dark.svg">
  <img alt="swing-it" src="docs/images/brand/wordmark-light.svg" height="52">
</picture>

# swing-it

**한국 주식(KOSPI·KOSDAQ) 리서치 저장소 — 알파 가설을 "자기 자신의 랜덤 버전을 이기는가"로 심사하는 통계적 검증 프레임워크.** 산출물은 전략이 아니라 판정문입니다.

섹터 수급 관측 화면과 일일 리포트는 [`sector-flow`](https://github.com/younghwan91/sector-flow)에서 관리하며, 스윙·미너비니·GA 연구는 [`feature-combined-strategy`](https://github.com/younghwan91/swing-it/tree/feature-combined-strategy) 브랜치에 있습니다.

[![CI](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml/badge.svg)](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-younghwan--chae-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/younghwan-chae/)

[가이드](docs/guide.md) · [알파 연구](docs/alpha-research.md) · [가드레일](docs/GUARDRAILS.md) · [English](README.en.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="시뮬레이션 5,000개 중 신호 없는 랜덤 전략의 절반가량이 6폴드 중 5폴드 양수를 통과합니다. 그래서 판별 기준은 폴드 수가 아니라 자기 랜덤 버전의 95 백분위를 이기는가입니다." src="docs/images/hero-light.png" width="100%">
</picture>

<p align="center"><sub>시뮬레이션 5,000개 중 신호 없는 랜덤 전략의 55%가 6폴드 중 5폴드 양수를 통과합니다. 그래서 폴드 수가 아니라 자기 랜덤 버전의 95 백분위를 기준으로 삼습니다.</sub></p>

## 핵심 결과

심사한 가설 6개 중 통과한 것은 PEAD 하나이고, 나머지는 모두 기각했습니다. 기각도 통과와 같은 형식의 판정문으로 남깁니다.

- **통과 — PEAD(실적 드리프트).** 유니버스 대비 초과수익 약 +8%p/년, t ≈ 2.16, 비용 후 Sharpe 0.65. 상장폐지 종목을 넣으면 벤치마크가 더 보수적으로 바뀝니다. [판정](research/logs/survivorship_bias/VERDICT.md)
- **기각 — 미너비니식 돌파.** 포트폴리오 성과는 레버리지·복리 효과였고, 트레이드 기대값 −0.029R 은 랜덤 널(+0.078R) 아래입니다. [판정](research/logs/minervini_prop/VERDICT.md)
- **기각 — 눌림목 평균회귀.** 전제인 고승률이 성립하지 않았고(35%), −0.329R 로 널(−0.267R)보다 낮습니다. [판정](research/logs/pullback_prop/VERDICT.md)
- **기각 — 기관 수급 가속.** 질량을 시총·거래대금 어느 쪽으로 잡아도 0과 구분되지 않습니다(+0.005R, CI [−0.095, +0.108]). 데이터 부족으로 먼저 VOID 가 났고, 백필 뒤 사전등록 그대로 재실행해 기각했습니다. [판정](research/logs/inst_flow_accel/VERDICT.md)
- **기각 — 국면 오프스위치(200일선).** MDD 개선 +0.3%p 는 회전 널의 53 퍼센타일, 곧 타이밍이 아니라 쉬어 간 시간의 효과입니다. [판정](research/logs/regime_switch/VERDICT.md)

개미 투매 역발상·실적 서프라이즈 집중 등 나머지 기각과 근거 숫자는 [판정 기록](docs/alpha-research.md#3-판정-기록)에 있습니다.

## Quick start

```bash
git clone https://github.com/younghwan91/swing-it && cd swing-it
uv venv && uv pip install -e ".[viz,dev]"     # TimescaleDB 를 쓰면 pg extra 를 더합니다
cp .env.example .env                          # KR_QUANT_DB 접속정보 (비우면 로컬 SQLite 를 씁니다)

uv run python research/experiments/prop_gate.py   # 심사 배터리 + 랜덤 음성대조 — DB·API 키 없이 1초
```

실행하면 50회 랜덤 음성대조에서 신호 없는 전략이 6폴드 중 5폴드 양수를 46% 확률로 통과하는 결과를 바로 확인합니다.

> **데이터 수집은 이 저장소에 없습니다.** DART·키움·KRX·네이버 커넥터와 TimescaleDB 적재는 [quant-airflow](https://github.com/younghwan91/quant-airflow)가 맡고, 이 저장소는 그 DB를 읽기만 합니다.

## 무엇을 하나

| 명령 | 하는 일 | DB |
|---|---|---|
| `sw-pead` | 게이트를 통과한 알파의 재현 백테스트를 실행합니다 | 읽기 전용 |
| `research/` + `swing_it.validation`·`diagnostics` | 알파 가설을 개별 트레이드 분포로 심사해 판정문과 시행 원장을 남깁니다 | 읽기 전용(배터리 자체는 불요) |
| `python -m swing_it.pipeline status` | 연구마다 11단계 중 어디까지 왔는지 원장에서 읽어 보여 줍니다 | 불요 |

## 왜 이렇게 만들었나

- **순수 노이즈도 6폴드 중 5폴드를 절반가량 통과합니다.** 신호가 전혀 없는 합성 전략 5,000개 중 55%가 그 기준을 넘습니다(`scripts/make_hero.py`로 재현). 폴드 수만으로는 신호를 가릴 수 없습니다.
- **자기 랜덤 버전의 95 백분위를 넘어야 통과합니다.** 랜덤 음성대조·purge/embargo·Deflated Sharpe를 공용 하버스에 고정했고, 이를 건너뛰면 CI 린트가 빌드를 멈춥니다.
- **기각도 통과와 같은 산출물입니다.** 모든 가설은 근거 숫자와 함께 `research/logs/*/VERDICT.md`에 남습니다. 지금까지 게이트를 통과한 알파는 PEAD 하나뿐입니다.

게이트 8개 관문, 11단계 파이프라인, 저장소 구조와 개발 명령은 [가이드](docs/guide.md)에서 자세히 볼 수 있습니다.

## 저장소 구조

```
src/swing_it/     라이브러리 — storage(DB 읽기 정문) · features · engine · strategies · validation · diagnostics · book · pipeline · news
research/         실험 러너(experiments/) · 신호(signals/) · 판정문과 시행 원장(logs/<study>/)
scripts/          CI 가드레일 린트 · 가드 변이 시험 · 그림 생성
tests/            단위·골든 시험 (DB·네트워크 불요)
examples/         합성 데이터 데모
docs/             가이드 · 파이프라인 · 가드레일 · 판정 기록
```

모듈 사이의 호출 관계, 데이터 흐름, DB 테이블과 환경 변수 명세는 [ARCHITECTURE.md](ARCHITECTURE.md)에 있습니다.

## 설정

| 항목 | 설명 | 기본값 |
|---|---|---|
| `KR_QUANT_DB` | TimescaleDB 접속 문자열(`postgresql://…`). `pg` extra 가 필요합니다 | 비우면 `data/swing_it.db` SQLite |
| `ANTHROPIC_API_KEY` | 뉴스 판정(`swing_it.news`)에만 씁니다 | 없음 |
| `SWING_DART_DBS` | DART 공시 SQLite 경로 목록(`features/catalysts.py`) | 형제 저장소 경로 |
| `sw-pead --earnings-csv … --horizon … --adv-floor … --top-n …` | PEAD 재현 백테스트 인자. `--earnings-csv` 는 필수이고 `--adv-floor` 단위는 백만원입니다 | horizon 60 · adv-floor 20000 · top-n 5 |

개발 명령:

```bash
uv run --extra dev pytest -q                                              # 시험
uv run --extra dev ruff check src/ tests/ research/ scripts/ examples/   # 린트 (CI 와 같은 범위)
uv run python scripts/check_guardrails.py                                 # 가드레일 린트
```

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/guide.md`](docs/guide.md) | 알파 심사 프레임워크 · 저장소 구조 · 개발 및 테스트 명령 |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 데이터 흐름 · 모듈 의존 그래프 · DB·환경 변수·외부 API 명세 |
| [`AUDIT_MASTER.md`](AUDIT_MASTER.md) | 정적 코드 감사 결과와 등급별 패치 로드맵 |
| [`AGENTS.md`](AGENTS.md) | 코딩 에이전트 작업 지침 (`CLAUDE.md` 는 이 파일의 링크) |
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
