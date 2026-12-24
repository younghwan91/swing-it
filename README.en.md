<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/brand/wordmark-dark.svg">
  <img alt="swing-it" src="docs/images/brand/wordmark-light.svg" width="176" height="52">
</picture>

# swing-it

**A statistical validation framework for Korean equities (KOSPI · KOSDAQ) that evaluates alpha hypotheses against randomized controls.**

The output is a verdict, not a strategy. Sector-flow views live in [`sector-flow`](https://github.com/younghwan91/sector-flow); swing, Minervini, and GA studies live on the [`feature-combined-strategy`](https://github.com/younghwan91/swing-it/tree/feature-combined-strategy) branch.

[![CI](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml/badge.svg)](https://github.com/younghwan91/swing-it/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

[Guide](docs/guide.md) · [Alpha Research](docs/alpha-research.md) · [Guardrails](docs/GUARDRAILS.md) · [한국어](README.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
  <img alt="Across 5,000 strategies with shuffled entry dates, 55% still pass 5 of 6 positive folds. The bar is the 95th percentile of a randomized control, not fold count." src="docs/images/hero-light.png" width="100%">
</picture>

<p align="center"><sub>Across 5,000 strategies with shuffled entry dates, 55% still pass 5 of 6 positive folds. The bar is the 95th percentile of a randomized control, not fold count.</sub></p>

## Key results

Of six alpha hypotheses judged, only PEAD kept its relative-excess verdict; the remaining five alpha hypotheses and one risk overlay were all rejected. Rejections get the same verdict format as passes.

- **Kept (relative excess) — PEAD (earnings drift).** Excess return over the eligible universe (~+8%p/yr, net Sharpe 0.65 in the original baseline) holds after restoring delisted names (Sharpe 1.20 → 1.49) and `RV-1` convention fixes (1-day lag, delisting exit, periodic-filing date; t = 2.61 at 2x cost). This is relative to the equal-weight universe rather than cap-weighted KOSPI, and the concentrated/per-trade gate was not supported. [Survivorship verdict](research/logs/survivorship_bias/VERDICT.md) · [Re-verification RV-1](research/logs/pead_reverify/RESULTS.md)
- **Rejected — Minervini-style breakout.** Portfolio performance came from leverage and compounding; per-trade expectancy (−0.029R) sits below the randomized control (+0.078R). [Verdict](research/logs/minervini_prop/VERDICT.md)
- **Rejected — pullback mean reversion.** The high-win-rate premise failed (35%), and expectancy (−0.329R) falls below the randomized control (−0.267R). [Verdict](research/logs/pullback_prop/VERDICT.md)
- **Rejected — institutional flow acceleration.** The traded-value arm (v2) was rejected (+0.028R, top-5 monster share 125%), and v1's Aug 2026 NO-GO (+0.005R) proved the best of 11 rebalance phases. The corrected `as-of` market-cap rerun (`IFA-2`) was VOID on 2017 coverage (66.7% < 85%), though all 11 phases were negative (−0.195R to −0.025R). [Verdict](research/logs/inst_flow_accel/VERDICT.md)
- **Rejected — regime off-switch (200-day MA).** In `RV-1`, the earlier hedged-book Sharpe 0.85 and +0.3%p drawdown gain were withdrawn (Sharpe 0.52–0.89 across grid start dates), and switching worsened MDD across all arms (−1.88%p to −2.73%p, 12th–31st pct of the rotation null), keeping NO-GO. [Verdict](research/logs/regime_switch/VERDICT.md)

The remaining rejections (retail-capitulation contrarian, earnings-surprise concentration) and supporting numbers are in the [verdict record](docs/alpha-research.md#3-판정-기록).

## Quick start

```bash
git clone https://github.com/younghwan91/swing-it && cd swing-it
uv run python research/experiments/prop_gate.py   # Screening battery + randomized control — 1s, no DB or API keys
```

Running this shows 46% of 50 strategies with shuffled entry dates still passing 5 of 6 positive folds.

> **Data collection is not in this repository.** DART, Kiwoom, KRX, and Naver connectors and TimescaleDB ingestion belong to [quant-airflow](https://github.com/younghwan91/quant-airflow); this repo only reads from that DB.

## What it does

| Command | Role | DB |
|---|---|---|
| `sw-pead` | Reproducible backtest of the gate-passing alpha | Read-only |
| `research/` + `swing_it.validation` · `diagnostics` | Screening battery that evaluates alpha hypotheses on per-trade distributions; writes verdicts and trial ledgers | Read-only (none for battery) |
| `python -m swing_it.pipeline status` | Reads the ledger for each study and shows progress across the 11 stages | None |

## Why it's built this way

- **Shuffled entries still pass 5 of 6 positive folds roughly half the time.** Drawing from a synthetic pool with a positive mean (+0.09R), 55% of 5,000 strategies clear that bar after their entry dates are shuffled (reproducible via `scripts/make_hero.py`). Pure noise with a zero mean clears it 10% of the time. Fold count is not evidence of an entry signal.
- **The bar is the 95th percentile of a randomized control.** Random negative controls, purge/embargo, and Deflated Sharpe are fixed in the shared harness, and a CI lint fails the build if any gate bypasses it.
- **Rejection is a first-class deliverable.** Every hypothesis leaves a verdict with supporting numbers in `research/logs/*/VERDICT.md`. Across six alpha hypotheses judged so far, only PEAD has kept its relative-excess verdict.

The 8-check gate, 11-stage pipeline, repository layout, environment variables and `sw-pead` options, and development commands are in the [Guide](docs/guide.md). Data flow between modules and the DB and external API interfaces are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Docs

| Document | Contents |
|---|---|
| [`docs/guide.md`](docs/guide.md) | Alpha screening framework, repository layout, settings, and dev commands (Korean) |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Data flow, module dependency graph, DB / env var / external API interfaces (Korean) |
| [`AUDIT_MASTER.md`](AUDIT_MASTER.md) | Static code audit findings and graded patch roadmap (Korean) |
| [`ROADMAP.md`](ROADMAP.md) | Remaining audit work by priority, tracking issues, and next architecture steps (Korean) |
| [`AGENTS.md`](AGENTS.md) | Instructions for coding agents; `CLAUDE.md` imports this file (Korean) |
| [`docs/alpha-research.md`](docs/alpha-research.md) | Full verdict logs, gate architecture, edge anatomy, guardrail lints, data schema (Korean) |
| [`docs/GUARDRAILS.md`](docs/GUARDRAILS.md) | Canonical research discipline — pre-registration template & definition of done (Korean) |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | 11 stages — stage functions, gate rules, adding a study, what it cannot prevent (Korean) |
| [`docs/execution/DESIGN.md`](docs/execution/DESIGN.md) | Order execution design, unimplemented (Korean) |
| [`docs/pead-strategy.md`](docs/pead-strategy.md) | Sole gate-passing alpha and reproducible CLI `sw-pead` (Korean) |
| `research/logs/*/VERDICT.md` | Per-hypothesis verdicts; rejections are logged in the same format as passes (Korean) |

## Tools by the same author

- [kiwoom-client](https://github.com/younghwan91/kiwoom-client) — Kiwoom REST API Python client (with MCP server)
- [fin-checkup](https://github.com/younghwan91/fin-checkup) — Listed-company financial traffic lights from DART filings (measurements only, not advice)
- [krx-quant-core](https://github.com/younghwan91/krx-quant-core) — Shared KRX quant core (costs, risk, portfolio) used by this repo
- [portfolio-research](https://github.com/younghwan91/portfolio-research) — US equity factor research that charges for its own search; rejections ship too

## Contributing & contact

- **Author**: Younghwan Chae (채영환) · [GitHub](https://github.com/younghwan91) · [LinkedIn](https://www.linkedin.com/in/younghwan-chae/)
- **Quant stack**: View the full open-source quant stack on my [GitHub profile](https://github.com/younghwan91).
- **Issues & feedback**: Report bugs, ask questions, or suggest features in [GitHub Issues](https://github.com/younghwan91/swing-it/issues).

## License

MIT — [LICENSE](LICENSE).
