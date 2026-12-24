"""Typed runtime settings: the environment variables the package reads and its HTTP retry policies.

One place for the knobs that used to be scattered as ``os.environ.get("...")`` calls and
literal timeouts/backoffs in the call sites. Standard library only — :mod:`swing_it.storage`
imports this, and storage runs inside the Airflow live mount (see ``ARCHITECTURE.md``).

**Read at call time.** :func:`load_settings` reads the environment every time it is called;
nothing is cached at import. :func:`swing_it.storage.load_env_db` writes ``KR_QUANT_DB`` back
into ``os.environ`` and tests use ``monkeypatch.setenv``; both must be seen by the next read.

**Not here on purpose:** pre-registered research constants (ADV floors, horizons, seeds, cost
bps, thresholds in ``strategies/``·``validation/``·``book/``·``research/``). They are part of
pre-registered experiments (``docs/GUARDRAILS.md``) and stay next to the code that registered them.
See ``docs/design/typed-config.md``.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

#: Postgres DSN of the shared TimescaleDB (``kr_quant``). Unset or empty → local sqlite.
ENV_KR_QUANT_DB = "KR_QUANT_DB"
#: Anthropic API key for the news judge and the labelset evaluation.
ENV_ANTHROPIC_API_KEY = "ANTHROPIC_API_KEY"
#: DART copy sqlite paths, ``os.pathsep``-separated (:func:`swing_it.features.catalysts.dart_db_paths`).
ENV_SWING_DART_DBS = "SWING_DART_DBS"
#: Thread cap for numba/BLAS; :func:`swing_it.book.pool.fork_pool` warns when it is absent.
ENV_OMP_NUM_THREADS = "OMP_NUM_THREADS"

#: Seconds :func:`swing_it.storage.connect` waits for Postgres to accept the connection
#: (libpq ``connect_timeout``). Without it an unreachable DB hangs an unattended run forever.
PG_CONNECT_TIMEOUT_S = 10


@dataclass(frozen=True)
class Settings:
    """Environment-backed settings, raw as read (``None`` = the variable is not set).

    Values are kept as the strings the environment holds: an empty string stays ``""`` so each
    call site keeps its own rule (most treat empty as unset; ``fork_pool`` only checks presence).
    Secrets (the DSN may carry a password, the API key) are left out of ``repr``.

    Attributes:
        kr_quant_db: ``KR_QUANT_DB``.
        anthropic_api_key: ``ANTHROPIC_API_KEY``.
        swing_dart_dbs: ``SWING_DART_DBS`` (unsplit).
        omp_num_threads: ``OMP_NUM_THREADS``.
    """

    kr_quant_db: str | None = field(default=None, repr=False)
    anthropic_api_key: str | None = field(default=None, repr=False)
    swing_dart_dbs: str | None = None
    omp_num_threads: str | None = None


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Read :class:`Settings` from ``environ`` (default: ``os.environ`` at the time of the call).

    Args:
        environ: Mapping to read instead of the process environment (tests).

    Returns:
        A frozen :class:`Settings`. Missing variables are ``None``.
    """
    env = os.environ if environ is None else environ
    return Settings(
        kr_quant_db=env.get(ENV_KR_QUANT_DB),
        anthropic_api_key=env.get(ENV_ANTHROPIC_API_KEY),
        swing_dart_dbs=env.get(ENV_SWING_DART_DBS),
        omp_num_threads=env.get(ENV_OMP_NUM_THREADS),
    )


# --- HTTP retry policies ---------------------------------------------------------

#: Status codes the Anthropic clients treat as transient (rate limit, 5xx, overloaded).
RETRYABLE_STATUSES: tuple[int, ...] = (429, 500, 502, 503, 529)


@dataclass(frozen=True)
class HttpPolicy:
    """Timeout and retry schedule of one HTTP call site. Values are copied verbatim from the call sites.

    Attributes:
        timeout_s: Per-request timeout passed to httpx (seconds).
        max_attempts: Total tries including the first one.
        backoff_base_s: First wait (``exponential``) or the wait unit (``linear``: ``base * n`` before try ``n + 1``).
        backoff_max_s: Cap on the wait (``exponential``); ``math.inf`` when the site has none.
        backoff_factor: Multiplier between waits (``exponential`` only).
        backoff: ``"exponential"`` (``wait = min(wait * factor, max)``) or ``"linear"``.
        retry_statuses: Status codes that are retried; anything else returns or raises at once.
    """

    timeout_s: float
    max_attempts: int
    backoff_base_s: float
    backoff_max_s: float = math.inf
    backoff_factor: float = 2.0
    backoff: Literal["exponential", "linear"] = "exponential"
    retry_statuses: tuple[int, ...] = RETRYABLE_STATUSES


#: Idempotent judge calls (:meth:`swing_it.news.judge.BatchJudge._http`): 6 tries, waits 5, 10, 20, 40, 80 s (cap 300).
#: Transport errors are retried on the same schedule — these calls change nothing on the server.
JUDGE_HTTP = HttpPolicy(timeout_s=120.0, max_attempts=6, backoff_base_s=5.0, backoff_max_s=300.0)

#: Batch create (:meth:`swing_it.news.judge.BatchJudge.submit`): only a 429 is retried (60 retries, 60 s doubling to 600 s,
#: ``retry-after`` wins). A 5xx/transport error is never retried — the create may have been billed.
JUDGE_CREATE_HTTP = HttpPolicy(
    timeout_s=120.0, max_attempts=61, backoff_base_s=60.0, backoff_max_s=600.0, retry_statuses=(429,)
)

#: Requests per Message Batch (API limit 100k / 256 MB) — :data:`swing_it.news.judge.CHUNK`.
JUDGE_BATCH_CHUNK = 10_000

#: Labelset Messages calls (:func:`swing_it.news.labelset._post`): 4 tries, waits 5, 10, 15 s.
#: Network errors and non-JSON bodies are retried too. ``timeout_s``/``backoff_base_s`` are ints as in the original call.
LABELSET_HTTP = HttpPolicy(timeout_s=180, max_attempts=4, backoff_base_s=5, backoff="linear")
