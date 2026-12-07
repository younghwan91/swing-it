"""Declarative experiment recipes for the backtest engine (Step 5).

An :class:`ExperimentConfig` names the simulation paradigm, the per-arm
simulation params, and the comparison params. :func:`run_recipe` dispatches to
the right simulation module. The point: a *new* experiment is defined by data (an
:class:`ExperimentConfig`), not by copying a simulation loop or re-deriving
accounting conventions.

Only the cross-sectional (rank-tilt) paradigm is wired today — the event-driven
breakout path was removed with the strategy it served. Re-adding a paradigm means
adding a ``_run_*`` branch here, not a new accounting loop in a strategy file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import pandas as pd

from .panels import price_arrays, resolve_signal
from .sim_crosssectional import rank_tilt_backtest


@dataclass
class ArmSpec:
    """One arm of an experiment — how to turn panels into a return series/summary.

    ``backtest_kwargs`` →
    :func:`swing_it.engine.sim_crosssectional.rank_tilt_backtest`. The paradigm
    lives on :class:`ExperimentConfig.experiment_type`, not here — a per-arm
    ``kind`` field survived the event-driven removal with a single legal value
    and no reader, which is dead state that silently accepts any string.

    Attributes:
        name: Arm label (row index of :func:`run_recipe`'s table).
        backtest_kwargs: Keyword arguments forwarded to ``rank_tilt_backtest``.
    """

    name: str
    backtest_kwargs: dict = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """A declarative experiment definition consumed by :func:`run_recipe`.

    ``experiment_type`` selects the simulation module. For ``"cross_sectional"``,
    ``signal_panel`` optionally supplies a precomputed signal (else the
    ``earnings`` YoY panel is used).

    Attributes:
        experiment_type: Simulation paradigm; only ``"cross_sectional"`` is wired.
        arms: Arms to run on the same panels.
        adjust: Carried on the config; not read by :func:`run_recipe` today.
        signal_panel: Optional precomputed long ``code``/``date``/``signal`` panel.
    """

    experiment_type: str        # "cross_sectional"
    arms: list[ArmSpec]
    adjust: bool = True
    signal_panel: pd.DataFrame | None = None  # cross_sectional precomputed signal


# --- Cross-sectional (rank-tilt) ----------------------------------------------


def _run_cross_sectional(
    config: ExperimentConfig,
    prices: pd.DataFrame,
    earnings: pd.DataFrame | None,
    shares: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Run every arm of a cross-sectional config on one set of panels.

    Args:
        config: Experiment with ``experiment_type == "cross_sectional"``.
        prices: Long ``code``/``date``/``close``/``trade_value``.
        earnings: Long ``code``/``date``/``yoy`` panel (unused when
            ``config.signal_panel`` is set).
        shares: Accepted for signature symmetry; not used.

    Returns:
        ``(table, summaries)`` — per-arm ``n``/``sharpe``/``t_stat``/``cum_net``/
        ``hit_rate`` indexed by ``arm``, and ``{arm: rank_tilt_backtest summary}``.
    """
    pa = price_arrays(prices)
    C, V, codes, dates = pa.C, pa.V, pa.codes, pa.dates
    sig, age = resolve_signal(earnings, config.signal_panel, codes, dates)

    rows: list[dict] = []
    summaries: dict[str, dict] = {}
    for spec in config.arms:
        _, summary = rank_tilt_backtest(C, V, sig, dates, age=age, **spec.backtest_kwargs)
        summaries[spec.name] = cast(dict, summary)
        rows.append({"arm": spec.name, "n": summary["n"], "sharpe": summary["sharpe"],
                     "t_stat": summary["t_stat"], "cum_net": summary["cum_net"],
                     "hit_rate": summary["hit_rate"]})
    return pd.DataFrame(rows).set_index("arm"), summaries


def run_recipe(
    config: ExperimentConfig,
    prices: pd.DataFrame,
    earnings: pd.DataFrame | None,
    shares: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Dispatch an :class:`ExperimentConfig` to its simulation module.

    Args:
        config: The declarative experiment.
        prices: Long ``code``/``date``/``close``/``trade_value``.
        earnings: Long ``code``/``date``/``yoy`` panel (unused when
            ``config.signal_panel`` is set).
        shares: Passed through to the paradigm runner; currently unused.

    Returns:
        ``(table, verdicts)``:
            - cross-sectional: per-arm summary table + ``{arm: summarize_periods(...)}``.

    Raises:
        ValueError: ``config.experiment_type`` is not a wired paradigm.
    """
    if config.experiment_type == "cross_sectional":
        return _run_cross_sectional(config, prices, earnings, shares)
    raise ValueError(f"unknown experiment_type: {config.experiment_type!r}")
