"""swing-it — Korean equity strategy/feature analysis library.

Data collection lives in the quant-airflow repo (collectors/), not here.
Layers:
    storage        — read-side schema helpers (connect, read_prices, market_cap_asof)
    settings       — typed env-var settings and HTTP retry policies (read at call time)
    schemas        — TypedDict shapes of dict-shaped I/O (annotations only)
    price_adjust   — 수정주가 재구성(daily_bars → daily_bars_adjusted)
    core_layers    — krx-quant-core 미배포 레이어 지연 import
    features/      — feature engineering (signal raw material)
    engine/        — shared backtest primitives (metrics, panels, simulations)
    strategies/    — PEAD reference implementation
    validation/    — walk-forward folds, sensitivity sweeps, robust optimization
    diagnostics/   — post-backtest diagnostics (R-multiple distribution, fragility)
    book/          — monthly rebalance books (tranche rank / optimizer)
    pipeline/      — 11-stage pipeline ordering guardrails
    news/          — news LLM judging (pair generation, judge, ground truth)
"""

from __future__ import annotations

__version__ = "0.1.0"
