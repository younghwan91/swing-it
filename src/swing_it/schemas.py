"""Typed shapes of the dict-shaped public I/O — annotations only, nothing is converted.

Each ``TypedDict`` here names the keys one producer writes, copied from the code that builds the
dict. The producing and consuming functions use them as return/argument annotations; at runtime
the values stay plain ``dict`` (JSON files and state written before this module stay readable).
Modules import these under ``TYPE_CHECKING`` only, so importing a module costs nothing extra.

Keys a producer may omit — or that older state files lack — are ``NotRequired``.
This module deliberately does **not** use ``from __future__ import annotations``: on Python 3.11
``TypedDict`` only recognises ``NotRequired`` when the annotation is evaluated, not a string.
See ``docs/design/typed-config.md``.
"""

from typing import Any, NotRequired, TypedDict

# --- news judge (swing_it.news.judge) --------------------------------------------------


class JudgeRequestParams(TypedDict):
    """:func:`swing_it.news.judge.request_params` — judge parameters besides the model input."""

    max_tokens: int
    thinking: dict[str, str]


class BatchRequestParams(JudgeRequestParams):
    """``params`` of one Message Batches request (:func:`swing_it.news.judge.build_request`).

    ``system`` is a plain string, or one ``{"type": "text", "text", "cache_control"}`` block when cached.
    """

    model: str
    system: str | list[dict[str, Any]]
    messages: list[dict[str, Any]]


class BatchRequest(TypedDict):
    """One Message Batches request ``{"custom_id", "params"}`` (:func:`swing_it.news.judge.build_request`)."""

    custom_id: str
    params: BatchRequestParams


class CostEstimate(TypedDict):
    """:func:`swing_it.news.judge.estimate_cost` — estimated batch cost (batch discount included)."""

    requests: int
    input_tokens: int
    cached_system_tokens: int
    output_tokens: int
    usd: float
    is_estimate: bool


class BatchStateEntry(TypedDict):
    """One item of ``state["batches"]`` in ``<run>.state.json`` (``BatchJudge._record_batch``, ``collect``).

    ``usage``/``measured_usd`` are added when the batch is collected; ``input_hashes`` is missing in
    state files written before input hashes were recorded (``collect`` reads it with ``.get``).
    """

    id: str
    chunk: int
    custom_ids: dict[str, str]
    input_hashes: NotRequired[dict[str, str]]
    submitted_at: str
    processed: bool
    usage: NotRequired[dict[str, int]]
    measured_usd: NotRequired[float]


class UncertainSubmit(TypedDict):
    """One item of ``state["uncertain_submits"]`` — a batch create whose outcome is unknown (``BatchJudge._uncertain``)."""

    chunk: int
    requests: int
    attempted_at: str
    error: str
    custom_ids: dict[str, str]
    input_hashes: dict[str, str]


# --- labelset (swing_it.news.labelset) -------------------------------------------------


class LabelFields(TypedDict):
    """The five v2 extraction fields (:data:`swing_it.news.labelset.FIELDS`) — :func:`~swing_it.news.labelset.rules_label`."""

    subject: str
    persistence: str
    sentiment_direction: int
    freshness: str
    reports_price_move: bool


class MessagesRequest(TypedDict):
    """A Messages API body (:func:`swing_it.news.labelset.haiku_request`) — the ``params`` of
    :func:`swing_it.news.judge.build_request`, so ``system`` is one ``cache_control`` text block (a string only when
    caching is off)."""

    model: str
    max_tokens: int
    system: str | list[dict[str, Any]]
    thinking: dict[str, str]
    messages: list[dict[str, Any]]


# --- validation -------------------------------------------------------------------------


class ICSummary(TypedDict):
    """:func:`swing_it.validation.ic.ic_summary` — NaN-filled when there are no days."""

    n_days: int
    mean: float
    nw_t: float
    icir_nonoverlap: float
    n_nonoverlap: int


class IndexSummary(TypedDict):
    """First/last-seen index summary inside :class:`SurvivorshipReport` (all ``None`` when nothing was present)."""

    min: int | None
    median: float | None
    max: int | None


class SurvivorshipReport(TypedDict):
    """:func:`swing_it.validation.universe_hygiene.survivorship_report` — report numbers, no verdict."""

    n_codes: int
    n_dates: int
    n_ever_present: int
    n_disappear_before_end: int
    frac_disappear_before_end: float
    n_full_span: int
    frac_full_span: float
    n_present_at_start: int
    survival_rate: float
    frac_first_seen_at_start: float
    frac_last_seen_at_end: float
    first_seen_idx: IndexSummary
    last_seen_idx: IndexSummary
