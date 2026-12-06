"""Panel construction helpers + session-scoped caching for the backtest engine.

Long (``code``/``date``/value) frames pivot to ``code × date`` numpy panels the
same way everywhere so no experiment re-derives the abs/reindex conventions.
A content-keyed session cache lets a parameter sweep pivot the same DB-loaded
frame once instead of on every run.

The market-generic pivots (``panel_pivot`` · ``forward_returns`` · ``lookup_panel``
· ``adv_panel``) live in ``krx_quant_core.backtest.panels`` and are re-exported
here. PEAD-specific panels (``yoy_panels``/``resolve_signal``) and the session
cache (``PanelCache``/``price_arrays``) stay in swing-it — the consumer process
owns cache state.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from krx_quant_core.backtest.panels import (
    adv_panel,
    forward_returns,
    lookup_panel,
    panel_pivot,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "PANEL_CACHE",
    "PanelCache",
    "PriceArrays",
    "adv_panel",
    "cached_panel_pivot",
    "forward_returns",
    "lookup_panel",
    "panel_pivot",
    "price_arrays",
    "ffill_axis1",
    "resolve_signal",
    "yoy_panels",
]


def ffill_axis1(C: np.ndarray) -> np.ndarray:
    """가로(날짜) 방향 앞 채우기 — NaN 만 채우고 값은 복사한다. 앞머리 NaN 은 그대로다. core ``_ffill_axis1_nb`` 와 비트까지 같다.

    Args:
        C: 2차원 ``codes × dates`` 배열(float64 로 바꿔 읽는다).

    Returns:
        같은 모양의 새 float64 배열. 입력은 건드리지 않는다.
    """
    C = np.asarray(C, dtype=np.float64)
    idx = np.where(~np.isnan(C), np.arange(C.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    return C[np.arange(C.shape[0])[:, None], idx]


def yoy_panels(
    earnings_panel: pd.DataFrame, codes: Sequence[str], dates: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Pivot the long earnings panel to code×date ``yoy`` and ``age_days`` arrays.

    Args:
        earnings_panel: Long ``code``/``date``/``yoy`` (+ optional ``age_days``).
        codes: Row axis (stock codes) of the output arrays.
        dates: Column axis (dates) of the output arrays.

    Returns:
        ``(yoy, age)`` float arrays of shape ``(len(codes), len(dates))``; missing
        cells are ``NaN``, and ``age`` is all ``NaN`` without an ``age_days`` column.
    """
    if "age_days" not in earnings_panel.columns:
        yoy = (
            earnings_panel.pivot_table(index="code", columns="date", values="yoy", aggfunc="first")
            .reindex(index=codes, columns=dates).to_numpy(float)
        )
        return yoy, np.full_like(yoy, np.nan)
    # 두 값을 한 번에 피벗한다 — 같은 (code, date) 그룹을 두 번 만들던 자리다(#27 L15). ``first`` 는 열마다 따로
    # 결측을 건너뛰므로 칸 값은 한 값씩 피벗한 것과 같다. 한쪽 값이 전부 NaN 인 행·열을 지우는 범위만 다른데,
    # 아래 reindex 가 빠진 칸을 NaN 으로 되살리므로 결과 배열은 같다(tests/test_perf_equivalence.py).
    both = earnings_panel.pivot_table(index="code", columns="date", values=["yoy", "age_days"], aggfunc="first")
    return _pivot_part(both, "yoy", codes, dates), _pivot_part(both, "age_days", codes, dates)


def _pivot_part(table: pd.DataFrame, value: str, codes: Sequence[str], dates: Sequence[str]) -> np.ndarray:
    """여러 값 ``pivot_table`` 에서 한 값의 ``codes × dates`` float 배열.

    Args:
        table: ``values=[...]`` 로 만든 피벗(열 = (값, 날짜)).
        value: 꺼낼 값 이름.
        codes: 행 축.
        dates: 열 축.

    Returns:
        ``(len(codes), len(dates))`` float64 배열. 그 값이 전부 NaN 이라 피벗에서 빠졌으면 전부 NaN.
    """
    if value not in table.columns.get_level_values(0):
        return np.full((len(codes), len(dates)), np.nan)
    return table[value].reindex(index=codes, columns=dates).to_numpy(float)


def resolve_signal(
    earnings_panel: pd.DataFrame | None,
    signal_panel: pd.DataFrame | None,
    codes: Sequence[str],
    dates: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sig, age)`` code×date arrays from the YoY panel or a precomputed
    ``signal_panel`` (long ``code``/``date``/``signal`` — e.g. a PEAD+value blend
    from :func:`swing_it.features.fundamentals.blend_rank`). Freshness (``age``)
    only applies to the raw YoY path; it is ``NaN`` for a precomputed signal.

    Args:
        earnings_panel: Long ``code``/``date``/``yoy`` panel, used when
            ``signal_panel`` is ``None`` (may be ``None`` otherwise).
        signal_panel: Optional precomputed long ``code``/``date``/``signal`` panel;
            takes precedence over ``earnings_panel``.
        codes: Row axis (stock codes) of the output arrays.
        dates: Column axis (dates) of the output arrays.

    Returns:
        ``(sig, age)`` float arrays of shape ``(len(codes), len(dates))``.
    """
    if signal_panel is not None:
        sig = (
            signal_panel.pivot_table(index="code", columns="date", values="signal", aggfunc="first")
            .reindex(index=codes, columns=dates).to_numpy(float)
        )
        return sig, np.full_like(sig, np.nan)
    return yoy_panels(earnings_panel, codes, dates)


# --- Session-scoped LRU cache for panel construction ---------------------------
#
# DataFrames are unhashable, so functools.lru_cache can't wrap panel_pivot
# directly. This is a small content-keyed LRU: a parameter sweep that repeatedly
# pivots the same DB-loaded frame (same content) hits the cache instead of
# re-pivoting. Keyed on the value column + shape + a stable content digest so two
# equal-content-but-distinct frame objects share an entry.


def _panel_cache_key(prices: pd.DataFrame, value: str) -> tuple:
    """Content key for :class:`PanelCache`: value column, shape and a SHA-1 digest.

    Args:
        prices: Long frame with ``code``, ``date`` and ``value`` columns.
        value: Column to be pivoted.

    Returns:
        ``(value, shape, digest)`` over the ``code``/``date``/``value`` columns
        (index excluded), so equal-content frames share a key.
    """
    sub = prices[["code", "date", value]]
    digest = hashlib.sha1(
        pd.util.hash_pandas_object(sub, index=False).to_numpy().tobytes()
    ).hexdigest()
    return (value, sub.shape, digest)


class PanelCache:
    """A tiny content-keyed LRU cache for :func:`panel_pivot` results.

    Args:
        maxsize: Maximum number of cached pivots (LRU eviction beyond it).

    Attributes:
        maxsize: Maximum number of cached pivots.
        hits: Cache hits since construction or the last :meth:`clear`.
        misses: Cache misses since construction or the last :meth:`clear`.
    """

    #: 기본 4 = (close, trade_value) x 서로 다른 prices 프레임 2개. 스윕은 같은
    #: 프레임을 재사용하므로 이걸로 캐시 이득은 그대로 나온다. 전 종목 code x date
    #: float64 피벗 하나가 ~50MB 라, 이 상한이 곧 상주 메모리 상한이다 — 모든 전략
    #: 진입점이 이 캐시를 타게 된 뒤로는 상한이 넉넉할수록 안전한 게 아니라 위험하다.
    def __init__(self, maxsize: int = 4) -> None:
        self.maxsize = maxsize
        self._store: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def panel_pivot(self, prices: pd.DataFrame, value: str) -> pd.DataFrame:
        """Cached :func:`panel_pivot` — return the stored pivot for equal content.

        Args:
            prices: Long frame with ``code``, ``date`` and ``value`` columns.
            value: Column to pivot.

        Returns:
            The ``code × date`` pivot (abs) — a fresh copy on every call, so a caller
            that edits it cannot change what the next lookup returns (#26 L8). A
            read-only view was rejected: pandas does not enforce ``writeable=False``
            through every write path (``.loc`` can consolidate into a new block), and
            the one in-tree caller (:func:`price_arrays`) copies anyway. The copy is
            transient, so resident memory stays bounded by ``maxsize``.
        """
        key = _panel_cache_key(prices, value)
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key].copy()
        self.misses += 1
        result = panel_pivot(prices, value)
        self._store[key] = result
        if len(self._store) > self.maxsize:
            self._store.popitem(last=False)  # evict least-recently-used
        return result.copy()

    def clear(self) -> None:
        """Drop every cached pivot and reset the hit/miss counters."""
        self._store.clear()
        self.hits = 0
        self.misses = 0


# Module-level session cache. Import and call ``PANEL_CACHE.panel_pivot(...)`` to
# share pivots across a sweep; call ``PANEL_CACHE.clear()`` between sessions.
PANEL_CACHE = PanelCache()


def cached_panel_pivot(prices: pd.DataFrame, value: str) -> pd.DataFrame:
    """Session-scoped cached wrapper over :func:`panel_pivot` (see :data:`PANEL_CACHE`).

    Args:
        prices: Long frame with ``code``, ``date`` and ``value`` columns.
        value: Column to pivot.

    Returns:
        The ``code × date`` pivot — the caller's own copy (see :meth:`PanelCache.panel_pivot`).
    """
    return PANEL_CACHE.panel_pivot(prices, value)


@dataclass(frozen=True)
class PriceArrays:
    """close/trade_value numpy panels plus their shared axes.

    A plain struct, not a closure — it holds only the four fields it needs, so
    it never pins an enclosing scope's frames alive.

    Attributes:
        C: Close panel, ``codes × dates`` (abs, own copy).
        V: Trade-value panel aligned to ``C`` (own copy).
        codes: Row axis (stock codes).
        dates: Column axis (dates).
    """

    C: np.ndarray          # close, codes x dates
    V: np.ndarray          # trade_value, aligned to C
    codes: list
    dates: list


def price_arrays(prices: pd.DataFrame, *, cache: bool = True) -> PriceArrays:
    """The close/trade_value prelude every backtest entry point opens with.

    Nine copies of these six lines had drifted apart on which frame supplied the
    axes; one helper means one convention. ``cache`` routes the two pivots
    through :data:`PANEL_CACHE`, so a parameter sweep over a fixed ``prices``
    pivots once instead of once per call.

    Both arrays own their data. :meth:`pandas.DataFrame.to_numpy` can return a
    view of the frame it came from, so handing back an un-copied array would let
    one backtest's write corrupt the next one's prices through the shared cache.
    ``V`` happens to be materialised by the reindex today, but callers must not
    have to know which of the two is safe — so the rule is uniform.

    Args:
        prices: Long ``code``/``date``/``close``/``trade_value`` frame.
        cache: Route the pivots through :data:`PANEL_CACHE` (default) instead of
            pivoting afresh.

    Returns:
        :class:`PriceArrays` with ``C``/``V`` on the close pivot's axes.
    """
    pivot = cached_panel_pivot if cache else panel_pivot
    close = pivot(prices, "close")
    tval = pivot(prices, "trade_value")
    dates = list(close.columns)
    codes = list(close.index)
    C = close.to_numpy(float).copy()
    V = tval.reindex(index=codes, columns=dates).to_numpy(float).copy()
    return PriceArrays(C, V, codes, dates)
