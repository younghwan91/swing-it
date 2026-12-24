"""(기사, 종목) 쌍을 Message Batches API 로 판정한다 — daytrade-it ``scripts/eval/judge_batch.py`` 이식.

    # 비용 추정만(API 호출 없음)
    python -m swing_it.news.judge --pairs data/eval/persistence_swing/pairs/swing_2023-03_2026-02.jsonl \\
        --days 2025-03-01..2025-08-31 --sample 29932 --seed 1 --budget-usd 8 --run stage2 --dry-run
    # 제출·폴링·캐시 기록(재개 가능: 죽으면 같은 명령을 다시 돌린다)
    python -m swing_it.news.judge ... (같은 인자, --dry-run 없이)

**출처:** daytrade-it 브랜치 ``research/news-persistence-judge`` @ ba0662a. 안전 동작은 그대로다 —
예산 가드, 재개 가능한 상태 파일, 배치 생성은 절대 재시도하지 않음(5xx·전송 오류 → ``SubmitUncertain``,
``--adopt-batch``), 스키마 오류 파일, 입력 해시로 캐시 행 검증, ``MAX_ATTEMPTS``. raw httpx(SDK 없음).
기본값은 스윙 2호 판정 그대로다: 모델 ``claude-haiku-5-5``(``temperature`` 를 받지 않아 빼고,
``thinking: disabled`` — 운영 v2 를 판정한 Haiku 4.5 는 생각하지 않았다), 운영 v2 프롬프트 +
사전등록 보충 ``research/logs/news_persistence_swing/prompt_r3.txt``. **모델은 Haiku 5.5 만 받는다**(2026-10-12 —
Haiku 4.5 판정은 quant-airflow 018 이 ``legacy`` 스키마로 보관했다; :func:`check_model`).

**판정의 정본은 DB 원장이다(2026-10-09).** 배치를 수집할 때마다 결과를 quant-airflow ``article_judgments`` 에
judge 이름(:mod:`swing_it.news.judgments_db` — 모델·system·파라미터로 정해진다, 기본 = ``v2r3-haiku55``)으로 **먼저**
쓰고(실측 usage 토큰, judged_at = 배치 종료 시각·exact TRUE), 그다음 JSONL 작업 상태를 붙인다. DB 쓰기가 실패하면
배치를 처리 완료로 표시하지 않고 실패한다. 작업 상태 파일: ``data/eval/judge_runs/<judge>/`` 의 ``judgments.jsonl``·
``errors.jsonl`` (judge 단위 — 재판정 건너뛰기)과 ``<run>.state.json``·``<run>.batches.log``·``<run>.usage.jsonl``.

**이식하며 바뀐 것(2026-10-08):**

- **프롬프트 캐싱.** ``system`` 을 ``[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]``
  블록으로 보낸다. Haiku 5.5 실측: 보충 포함 system ≈1,044 토큰이 캐시된다(두 번째 요청 cache_read 1,044),
  user 턴(~1,030 토큰)은 캐시되지 않는다. 캐시 행의 ``input_hash`` 는 **평문 system 문자열**로 계산한다 —
  보내는 모양만 바뀌고 모델 입력은 같으므로 기존 판정 행이 그대로 유효하다(``--no-cache-system`` 으로 끈다).
- **비용은 추정이 아니라 측정한다.** 결과마다 실제 과금 usage(input / cache_creation / cache_read / output 토큰)를
  ``<state>.usage.jsonl`` 에 남기고(스키마 오류 응답도 과금되므로 포함), 배치별 합계·측정 금액을 상태 파일과
  요약에 싣는다. 1단계의 "$6.26" 은 글자수/토큰 추정이었고 실제 출력은 쌍당 ~97 토큰(가정 200)이었다.
- :func:`estimate_cost` 는 **여전히 추정**이다: 입력 = 글자수 ÷ ``--chars-per-token``(기본 1.0, 실측 ~1.3 이라
  ~30% 보수적), 출력 = ``--est-output-tokens``, 캐시되는 system 토큰은 첫 요청 1.25×(쓰기)·나머지
  ``--cache-hit-rate`` 비율만큼 0.1×(읽기). 배치 할인 50%.
- 판정 전 필터는 ``--prefilter`` 로만 켠다(기본 끔 — 쌍 생성기 :mod:`swing_it.news.pairs` 가 이미 거른다;
  1단계 실행도 ``prefiltered 0``). 켜면 :class:`~swing_it.news.prefilter.PairFilter` 파라미터를 받는다.

나머지 동작(daytrade-it 원문):

- Pairs already in the cache (rows ``{"key", "input_hash", "v2"}`` with v2 = asdict(features) + "score") are
  skipped only if the row's input_hash = sha256 of (model, system, user) of the request this pair would send
  now (``cache_row_valid``; legacy rows without a hash count only if the pair's input is unchanged by the body
  fallback); so are pairs that already failed in ``MAX_ATTEMPTS`` (3) distinct batches (errors file).
- Stratified sample: proportional allocation over the ``--stratify`` fields (largest remainder), seeded
  shuffle within each stratum -- deterministic for a given (pairs set, sample, seed) regardless of file order.
- A batch create is never retried: a 5xx/transport error records the attempt and fails loudly
  (``SubmitUncertain``); a rerun resubmits that chunk only if no unrecorded batch of that size is listed,
  else ``--adopt-batch ID`` records it.
- ``--max-submit N`` submits only N chunks per invocation and collects them (~100k requests-in-flight cap).
- One run at a time per judge cache (``JudgeBusy``); pairs another run has submitted or already judged are skipped.
- Resumable, no double spend: the attempt is saved before each create, so an interrupt leaves a trace. The chosen sample (keys, chunking, seed, args) is saved to the state file
  before the first submit; each batch id is appended to ``<state>.batches.log`` as soon as the create call
  returns, then recorded in the state. A completed run blocks drawing a fresh sample unless ``--new-run``.
- Key from ``ANTHROPIC_API_KEY`` only. 키는 어디에도 찍지 않는다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from swing_it._jsonl import end_last_line
from swing_it.news.judgments_db import JudgmentLedger, connect_db, spec_for_request
from swing_it.news.prefilter import PairFilter, add_filter_args, filter_from_args, keep_pair
from swing_it.news.prompt import (
    _MAX_OUTPUT_TOKENS,
    _SYSTEM,
    DEFAULT_MODEL,
    SchemaError,
    build_prompt,
    judgment_input_hash,
    parse_features,
    read_addendum,
    system_with_addendum,
)
from swing_it.settings import JUDGE_BATCH_CHUNK, JUDGE_CREATE_HTTP, JUDGE_HTTP, load_settings

if TYPE_CHECKING:
    from swing_it.news.judgments_db import JudgeSpec
    from swing_it.schemas import BatchRequest, BatchStateEntry, CostEstimate, JudgeRequestParams, UncertainSubmit

try:
    import fcntl
except ImportError:                             # Windows — 잠금 없이 돈다(BatchJudge.exclusive)
    fcntl = None  # type: ignore[assignment]

API = "https://api.anthropic.com"
REPO = Path(__file__).resolve().parents[3]
#: 판정 작업 상태(정본은 DB 원장): judge_runs/<judge>/{judgments.jsonl, errors.jsonl, <run>.state.json,
#: <run>.batches.log, <run>.usage.jsonl}. judgments/errors 는 judge 단위(재판정 건너뛰기), 나머지는 런 단위.
#: REPO 기준 절대경로 — cwd 상대였을 때 레포 밖에서 실행하면 캐시를 못 찾아 이미 판정한 쌍을 다시 제출·과금했다.
RUNS = REPO / "data" / "eval" / "judge_runs"
#: 사전등록(수정 1)이 고정한 보충. data/eval/persistence_swing/prompts/r3.txt 와 바이트 동일.
ADDENDUM = REPO / "research" / "logs" / "news_persistence_swing" / "prompt_r3.txt"
MODEL = DEFAULT_MODEL

#: (input, output) $/M by model (standard; the Batch API halves both). 판정 모델은 Haiku 5.5 하나뿐이다
#: (2026-10-12 결정) — 여기 없는 모델은 요청을 만들지 않는다(:func:`check_model`). 예전처럼 모르는 모델에 다른
#: 모델 가격을 조용히 쓰지 않는다.
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
BATCH_DISCOUNT = 0.5
#: Prompt-cache multipliers on the input price: 5-minute write, read.
CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.1
MAX_ATTEMPTS = 3  # same as live score_article (_MAX_RETRIES + 1)
CHUNK = JUDGE_BATCH_CHUNK  # requests per batch (API limit 100k / 256 MB); swing_it.settings
USAGE_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


class BudgetExceeded(RuntimeError):
    """The cost estimate of what would be submitted exceeds ``--budget-usd``: nothing is submitted."""

    pass


class SubmitUncertain(RuntimeError):
    """A batch create may or may not have happened (5xx / transport error): never retried."""


class JudgeBusy(RuntimeError):
    """다른 프로세스가 같은 판정 캐시로 돌고 있다 — 같이 돌면 같은 청크를 두 번 제출한다."""


#: How far before a failed create a listed batch may claim to be created (clock skew).
UNCERTAIN_SKEW = dt.timedelta(minutes=10)

#: A 429 on a batch create is a rejection (nothing queued, nothing billed), so -- unlike a
#: 5xx -- it is safe to retry: the concurrent-batch quota frees as earlier batches end.
CREATE_429_DELAY = JUDGE_CREATE_HTTP.backoff_base_s  # 60.0 s, doubling
CREATE_429_MAX_DELAY = JUDGE_CREATE_HTTP.backoff_max_s  # 600.0 s
CREATE_429_RETRIES = JUDGE_CREATE_HTTP.max_attempts - 1  # 60 retries after the first try

#: Per-request `errored` results that say nothing about the pair: the request was
#: rejected by the account, not judged (no credit, bad key, revoked permission).
#: They must not burn one of MAX_ATTEMPTS -- unlike `overloaded_error`/`api_error`,
#: which mean the model was actually asked.
NON_ATTEMPT_ERROR_TYPES = frozenset(
    {
        "invalid_request_error",  # includes "Your credit balance is too low"
        "authentication_error",
        "permission_error",
        "billing_error",
    }
)


def counts_as_attempt(row: dict) -> bool:
    """Whether an error row means this pair really got a judgement attempt.

    Args:
        row: ``errors.jsonl`` 한 행(``reason``·``detail``).

    Returns:
        ``expired``·``canceled`` 는 모델에 묻지 못했으니 False. 스키마·missing_result 는 항상 True. ``errored`` 는 오류 유형이
        :data:`NON_ATTEMPT_ERROR_TYPES`(계정 거절)가 아닐 때만 True.
    """
    if row.get("reason") in ("expired", "canceled"):
        return False  # the batch ended before the model was asked
    if row.get("reason") != "errored":
        return True  # schema / missing_result: the model did answer (or the batch did)
    detail = row.get("detail")
    error = detail.get("error") if isinstance(detail, dict) else None
    error_type = error.get("type") if isinstance(error, dict) else None
    return error_type not in NON_ATTEMPT_ERROR_TYPES


def retry_after_seconds(resp: httpx.Response, default: float) -> float:
    """`retry-after` in seconds, or `default` when the header is absent or unparsable.

    Args:
        resp: 429 응답.
        default: 헤더가 없거나 읽을 수 없을 때 쓸 초.

    Returns:
        대기 초(헤더 값이면 최소 1.0).
    """
    try:
        return max(float(resp.headers.get("retry-after")), 1.0)
    except (TypeError, ValueError):
        return default


def custom_id_of(key: str) -> str:
    """`uuid|code` -> API-safe custom_id (^[a-zA-Z0-9_-]{1,64}$).

    Args:
        key: 쌍 키 ``uuid|code``.

    Returns:
        ``|`` 를 ``_`` 로 바꾼 custom_id.
    """
    return key.replace("|", "_")


def build_request(pair: dict, model: str, addendum: str | None = None, cache_system: bool = True) -> BatchRequest:
    """한 쌍의 배치 요청. system = 운영 v2 ``_SYSTEM`` (+ ``"\\n\\n" + addendum``).

    ``cache_system`` 이면 system 을 ``cache_control: ephemeral`` 블록 하나로 보낸다 — 모델이 읽는 텍스트는
    평문 문자열과 같다(입력 해시도 평문으로 계산한다, :func:`request_input_hash`).

    Args:
        pair: 쌍 행(``key``·``code``·``name``·``title`` 필수, ``market``·``sector``·``body``·``category`` 선택).
        model: 판정 모델 id.
        addendum: system 뒤에 붙일 보충. ``None`` 이면 운영 v2 그대로.
        cache_system: system 을 ``cache_control`` 블록으로 보낼지.

    Returns:
        Message Batches 요청 ``{"custom_id", "params"}``.

    Raises:
        KeyError: 필수 필드가 빠졌을 때.
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때(:func:`check_model`).
    """
    system, user = build_prompt(
        code=pair["code"],
        name=pair["name"],
        market=pair.get("market"),
        sector=pair.get("sector"),
        title=pair["title"],
        body=pair.get("body") or "",
        category=pair.get("category"),
    )
    system = system_with_addendum(system, addendum)
    return {
        "custom_id": custom_id_of(pair["key"]),
        "params": {
            "model": model,
            "system": (
                [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                if cache_system
                else system
            ),
            "messages": [{"role": "user", "content": user}],
            **request_params(model),
        },
    }


def check_model(model: str) -> None:
    """판정 모델은 :data:`PRICES` 에 있는 것만(= Haiku 5.5). 아니면 ``ValueError`` — 요청을 만들기 전에 막는다.

    Args:
        model: 판정 모델 id.

    Raises:
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때.
    """
    if model not in PRICES:
        raise ValueError(f"판정 모델은 {sorted(PRICES)} 만 쓴다, got {model!r}")


def request_params(model: str) -> JudgeRequestParams:
    """모델 입력 외 판정 파라미터 — judge 정의(``judges.params``)의 일부.

    Args:
        model: 판정 모델 id.

    Returns:
        ``{"max_tokens", "thinking"}``.

    Raises:
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때(:func:`check_model`).
    """
    check_model(model)
    return {
        "max_tokens": _MAX_OUTPUT_TOKENS,
        # Haiku 5.5 rejects `temperature` (400 "`temperature` is deprecated for this model"), and it thinks by
        # default: the 400-token cap went entirely to thinking (pilot 2026-10-08: 320/500 empty, 90 truncated).
        # The live v2 judge (Haiku 4.5) never thought — disable to replicate it.
        "thinking": {"type": "disabled"},
    }


def judge_spec(model: str, addendum: str | None) -> JudgeSpec:
    """(모델, 보충) → 등록된 judge 정의. 맞는 이름이 없으면 :class:`JudgeCollision`.

    Args:
        model: 판정 모델 id.
        addendum: system 보충. ``None`` 이면 운영 v2 그대로.

    Returns:
        이 요청 정의에 맞는 judge 정의.

    Raises:
        JudgeCollision: 맞는 등록 judge 가 없을 때(:func:`~swing_it.news.judgments_db.spec_for_request`).
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때.
    """
    return spec_for_request(model, system_with_addendum(_SYSTEM, addendum), request_params(model))


def system_text(params: dict) -> str:
    """요청의 system 을 평문으로 — 문자열이든 텍스트 블록 목록이든.

    Args:
        params: 요청의 ``params``.

    Returns:
        system 평문(텍스트 블록이면 이어 붙인 것).
    """
    system = params["system"]
    if isinstance(system, str):
        return system
    return "".join(b["text"] for b in system if b.get("type") == "text")


def request_input_hash(req: Mapping[str, Any]) -> str:
    """(model, 평문 system, user) 해시 — 캐싱 블록이든 평문이든 같은 값(기존 캐시 행과 호환).

    Args:
        req: :func:`build_request` 가 만든 요청.

    Returns:
        :func:`~swing_it.news.prompt.judgment_input_hash` 값.
    """
    p = req["params"]
    return judgment_input_hash(p["model"], system_text(p), p["messages"][0]["content"])


def pair_input_hash(pair: dict, model: str, addendum: str | None = None) -> str:
    """Hash of the exact input `build_request` would send for this pair.

    Args:
        pair: 쌍 행.
        model: 판정 모델 id.
        addendum: system 보충.

    Returns:
        :func:`request_input_hash` 값.
    """
    return request_input_hash(build_request(pair, model, addendum))


def cache_row_valid(row: dict, pair: dict, model: str, addendum: str | None = None) -> bool:
    """Whether a cache row judged this pair's current input.

    Rows carry `input_hash`. Legacy rows (written before hashing) are valid only
    if the pair's current input hash equals the hash of the input the old
    pipeline sent -- body = the raw C1 summary (no title fallback) -- i.e. the
    pair's input didn't change.

    An **empty row is never valid**: callers that look a key up with
    ``cache.get(key, {})`` would otherwise fall into the legacy branch, where
    the absent row hashes to the pair's own current input and every unjudged
    pair reports as judged.

    Args:
        row: 캐시(``judgments.jsonl``) 행.
        pair: 쌍 행.
        model: 판정 모델 id.
        addendum: system 보충.

    Returns:
        이 행이 쌍의 현재 입력을 판정한 것이면 True.
    """
    if not row:
        return False
    current = pair_input_hash(pair, model, addendum)
    if "input_hash" in row:
        return row["input_hash"] == current
    legacy = {**pair, "body": pair["summary"]} if "summary" in pair else pair
    return pair_input_hash(legacy, model, addendum) == current


def _chars(req: Mapping[str, Any]) -> int:
    """요청 입력의 글자수(평문 system + 메시지 내용).

    Args:
        req: 배치 요청.

    Returns:
        글자수.
    """
    p = req["params"]
    return len(system_text(p)) + sum(len(m["content"]) for m in p["messages"])


def _cached_system(req: Mapping[str, Any]) -> bool:
    """요청이 system 을 ``cache_control`` 블록으로 보내는지.

    Args:
        req: 배치 요청.

    Returns:
        system 이 블록 목록이고 그중 하나라도 ``cache_control`` 이 있으면 True.
    """
    system = req["params"]["system"]
    return not isinstance(system, str) and any("cache_control" in b for b in system)


def prices_for(model: str) -> tuple[float, float]:
    """(input, output) 표준 $/M — 배치 할인 전.

    Args:
        model: 판정 모델 id.

    Returns:
        ``(입력 $/M, 출력 $/M)``.

    Raises:
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때.
    """
    check_model(model)
    return PRICES[model]


def estimate_cost(
    requests: Sequence[Mapping[str, Any]], chars_per_token: float, output_tokens: int, cache_hit_rate: float = 1.0
) -> CostEstimate:
    """**추정** 비용(배치 할인 포함). 실제 과금은 :func:`usage_cost` 로 결과의 usage 에서 잰다.

    입력 토큰 = 글자수 ÷ ``chars_per_token``. system 을 캐싱하는 요청이면 system 토큰을 따로 떼어,
    첫 요청은 캐시 쓰기(1.25×), 나머지는 ``cache_hit_rate`` 만큼 읽기(0.1×)·나머지 쓰기로 친다. 배치는 동시에
    처리돼 캐시 적중이 보장되지 않는다 — 적중률을 낮춰 잡으면 보수적이다. (system 이 모델의 최소 캐시 길이보다
    짧으면 실제로는 캐시되지 않는다 — 운영 v2 평문 system 만으로는 짧다.)

    Args:
        requests: 배치 요청 목록. 비면 :data:`MODEL` 가격으로 0 을 낸다.
        chars_per_token: 토큰당 글자수.
        output_tokens: 요청당 출력 토큰 가정.
        cache_hit_rate: 첫 요청 뒤 system 캐시 적중률(0~1).

    Returns:
        ``{"requests", "input_tokens", "cached_system_tokens", "output_tokens", "usd", "is_estimate"}``.

    Raises:
        ValueError: 모델이 :data:`PRICES` 에 없을 때.
    """
    model = requests[0]["params"]["model"] if requests else MODEL
    in_usd, out_usd = prices_for(model)
    total = round(sum(_chars(r) for r in requests) / chars_per_token)
    cached = [r for r in requests if _cached_system(r)]
    sys_tokens = round(sum(len(system_text(r["params"])) for r in cached) / chars_per_token)
    uncached = total - sys_tokens
    if cached:
        per = sys_tokens / len(cached)
        rest = len(cached) - 1
        writes = per * (1 + rest * (1 - cache_hit_rate))
        reads = per * rest * cache_hit_rate
    else:
        writes = reads = 0.0
    out = len(requests) * output_tokens
    usd = (
        (uncached + writes * CACHE_WRITE_MULT + reads * CACHE_READ_MULT) * in_usd + out * out_usd
    ) / 1e6 * BATCH_DISCOUNT
    return {
        "requests": len(requests),
        "input_tokens": total,
        "cached_system_tokens": sys_tokens,
        "output_tokens": out,
        "usd": usd,
        "is_estimate": True,
    }


def add_usage(total: dict, usage: dict | None) -> None:
    """결과 하나의 usage 토큰을 합계에 제자리로 더한다(:data:`USAGE_FIELDS` 만, 없으면 0).

    Args:
        total: 누적 합계(변경된다).
        usage: 결과의 ``usage`` 또는 ``None``.
    """
    for k in USAGE_FIELDS:
        total[k] = total.get(k, 0) + int((usage or {}).get(k) or 0)


def usage_cost(usage: dict, model: str) -> float:
    """측정 비용(배치 할인 포함) — 결과 usage 의 토큰 × 모델 가격, 캐시 쓰기 1.25×·읽기 0.1×.

    Args:
        usage: 토큰 합계(:data:`USAGE_FIELDS` 키).
        model: 판정 모델 id.

    Returns:
        측정 금액(USD).

    Raises:
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때.
    """
    in_usd, out_usd = prices_for(model)
    billed_in = (
        usage.get("input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0) * CACHE_WRITE_MULT
        + usage.get("cache_read_input_tokens", 0) * CACHE_READ_MULT
    )
    return (billed_in * in_usd + usage.get("output_tokens", 0) * out_usd) / 1e6 * BATCH_DISCOUNT


def select_days(pairs: list[dict], spec: str) -> list[dict]:
    """The pairs whose ``day`` is in ``spec``: ``A..B`` (inclusive) or a comma list.

    A7 needs *whole* days judged: the stratified sample spreads a partial budget
    evenly over every day, so a wave that stops early leaves no day complete and
    no day usable for the universe backtest. Restricting the pairs file to a few
    days first makes those days finish. File order is kept, so the downstream
    sample stays deterministic. A row without ``day`` raises ``KeyError``.

    Args:
        pairs: 쌍 행(``day`` = ISO 날짜).
        spec: ``YYYY-MM-DD..YYYY-MM-DD`` 또는 쉼표로 나눈 날짜 목록.

    Returns:
        ``spec`` 안의 날짜인 쌍(파일 순서 유지).

    Raises:
        KeyError: ``day`` 가 없는 행이 있을 때.
        ValueError: ``spec`` 이나 ``day`` 가 ISO 날짜가 아닐 때.
    """
    if ".." in spec:
        lo, hi = (dt.date.fromisoformat(x) for x in spec.split("..", 1))

        def wanted(day: dt.date) -> bool:
            """``lo..hi`` 안(양끝 포함)인지."""
            return lo <= day <= hi
    else:
        days = {dt.date.fromisoformat(x) for x in spec.split(",") if x}

        def wanted(day: dt.date) -> bool:
            """목록에 있는 날짜인지."""
            return day in days

    return [p for p in pairs if wanted(dt.date.fromisoformat(p["day"]))]


def _stratum(pair: dict, fields: list[str]) -> tuple[str, ...]:
    """쌍의 층 키 — ``fields`` 값의 문자열 튜플(없는 필드는 ``"None"``).

    Args:
        pair: 쌍 행.
        fields: 층을 나눌 필드 이름.

    Returns:
        층 키.
    """
    return tuple(str(pair.get(f)) for f in fields)


def stratified_sample(pairs: list[dict], n: int, fields: list[str], seed: int) -> list[dict]:
    """Proportional stratified sample, sorted by key. All pairs if n >= len(pairs).

    Args:
        pairs: 후보 쌍.
        n: 표본 크기.
        fields: 층 필드(최대 나머지 배분).
        seed: 층 안 무작위 추출 시드.

    Returns:
        키 순으로 정렬한 표본 — (쌍 집합, n, seed) 가 같으면 파일 순서와 무관하게 같다.
    """
    ordered = sorted(pairs, key=lambda p: p["key"])
    if n >= len(ordered):
        return ordered
    strata: dict[tuple[str, ...], list[dict]] = {}
    for p in ordered:
        strata.setdefault(_stratum(p, fields), []).append(p)
    total = len(ordered)
    quotas = {s: n * len(ps) / total for s, ps in strata.items()}
    alloc = {s: int(q) for s, q in quotas.items()}
    rest = n - sum(alloc.values())
    for s in sorted(strata, key=lambda s: (-(quotas[s] - alloc[s]), s))[:rest]:
        alloc[s] += 1
    rng = random.Random(seed)
    picked = []
    for s in sorted(strata):
        picked += rng.sample(strata[s], alloc[s])
    return sorted(picked, key=lambda p: p["key"])


def append_jsonl(path: Path, rows: Sequence[dict]) -> None:
    """JSONL 파일에 행들을 덧붙인다 — 디렉터리 만들기와 파일 열기는 행마다가 아니라 한 번(#27 L15).

    행마다 ``mkdir``+``open`` 하던 것과 파일 바이트가 같다: 같은 줄을 같은 순서로 같은 모드(``"a"``)로 쓴다.
    중간 행의 직렬화가 실패해도 앞 행들은 파일을 닫을 때 써진다(행마다 열던 때와 같다). 행이 없으면 아무것도
    하지 않는다(디렉터리도 만들지 않는다).

    Args:
        path: JSONL 파일.
        rows: 덧붙일 행.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    end_last_line(path)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _one_at_a_time(fn: Callable[..., Any]) -> Callable[..., Any]:
    """메서드를 :meth:`BatchJudge.exclusive` 안에서 돌린다. ``dry_run`` 은 아무것도 쓰지 않으니 잠그지 않는다.

    Args:
        fn: :class:`BatchJudge` 의 메서드.

    Returns:
        잠금을 쥐고 도는 같은 메서드.
    """
    @functools.wraps(fn)
    def locked(self: BatchJudge, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("dry_run"):
            return fn(self, *args, **kwargs)
        with self.exclusive():
            return fn(self, *args, **kwargs)

    return locked


class BatchJudge:
    """표본을 뽑아 Message Batches 로 제출·폴링·수집하는 재개 가능한 판정기.

    Args:
        client: HTTP 클라이언트.
        api_key: Anthropic API 키. 없으면 HTTP 호출에서 ``RuntimeError``.
        model: 판정 모델 id(:data:`PRICES` 에 있어야 한다).
        cache: 판정 캐시 ``judgments.jsonl``.
        errors: 오류 파일 ``errors.jsonl``.
        state: 런 상태 파일 ``<run>.state.json``.
        budget_usd: 추정 비용 상한.
        chars_per_token: 추정용 토큰당 글자수.
        est_output_tokens: 추정용 요청당 출력 토큰.
        chunk: 배치당 요청 수.
        addendum: system 보충.
        cache_system: system 프롬프트 캐싱.
        cache_hit_rate: 추정용 system 캐시 적중률.
        prefilter: 판정 전 필터. ``None`` 이면 끔.
        ledger: 판정 원장(DB). ``None`` 이면 원장에 쓰지 않는다(dry run).
        sleep: 대기 함수(테스트 주입용).
        log: 진행 로그 함수.

    Attributes:
        client: HTTP 클라이언트.
        api_key: API 키.
        model: 판정 모델 id.
        cache: 판정 캐시 경로.
        errors: 오류 파일 경로.
        state: 런 상태 파일 경로.
        budget_usd: 추정 비용 상한.
        chars_per_token: 토큰당 글자수(``--calibrate`` 가 고친다).
        est_output_tokens: 요청당 출력 토큰 가정.
        chunk: 배치당 요청 수.
        addendum: system 보충.
        cache_system: system 캐싱 여부.
        cache_hit_rate: 추정용 캐시 적중률.
        prefilter: 판정 전 필터.
        ledger: 판정 원장.
        sleep: 대기 함수.
        log: 진행 로그 함수.

    Raises:
        ValueError: ``model`` 이 :data:`PRICES` 에 없을 때(생성 시).
    """

    def __init__(
        self,
        *,
        client: httpx.Client,
        api_key: str | None,
        model: str,
        cache: Path,
        errors: Path,
        state: Path,
        budget_usd: float,
        chars_per_token: float = 1.0,
        est_output_tokens: int = 200,
        chunk: int = CHUNK,
        addendum: str | None = None,
        cache_system: bool = True,
        cache_hit_rate: float = 1.0,
        prefilter: PairFilter | None = None,
        ledger: JudgmentLedger | None = None,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        check_model(model)
        self.client = client
        self.api_key = api_key
        self.model = model
        self.cache, self.errors, self.state = cache, errors, state
        self.budget_usd = budget_usd
        self.chars_per_token = chars_per_token
        self.est_output_tokens = est_output_tokens
        self.chunk = chunk
        self.addendum = addendum
        self.cache_system = cache_system
        self.cache_hit_rate = cache_hit_rate
        self.prefilter = prefilter
        self.ledger = ledger
        self.sleep = sleep
        self.log = log
        self._locked = False

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """이 판정 캐시를 쓰는 실행을 한 번에 하나로 묶는다(``flock`` — 프로세스가 죽으면 커널이 푼다).

        상태 파일은 읽고-고쳐-쓰기라 둘이 같이 돌면 같은 청크를 두 번 제출하고 배치 id 를 잃는다. 안에서 다시 불러도 된다.
        ``fcntl`` 이 없는 플랫폼(Windows)에서는 잠그지 않는다.

        Raises:
            JudgeBusy: 다른 실행이 잠금을 쥐고 있을 때(기다리지 않는다).
        """
        if self._locked or fcntl is None:
            yield
            return
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        path = self.cache.with_name(self.cache.name + ".lock")
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise JudgeBusy(f"another process is judging with {self.cache} ({path} is locked)") from exc
            self._locked = True
            yield
        finally:
            self._locked = False
            os.close(fd)                        # 닫으면 잠금도 풀린다

    def _read_jsonl(self, path: Path) -> Iterator[dict]:
        """작업 파일의 행들. 쓰다 죽어 잘린 줄은 파일·줄 번호를 알리고 건너뛴다(판정의 정본은 DB 원장이다).

        Args:
            path: JSONL 파일. 없으면 아무 행도 없다.

        Yields:
            읽을 수 있는 행.
        """
        if not path.exists():
            return
        with path.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    self.log(f"WARNING {path}:{n}: unreadable line skipped")
                    continue
                yield row

    # --- local files ----------------------------------------------------------

    def _load_state(self) -> dict:
        """상태 파일을 읽는다.

        Returns:
            상태 dict. 파일이 없으면 ``{"batches": []}``.
        """
        if self.state.exists():
            return json.loads(self.state.read_text())
        return {"batches": []}

    def _save_state(self, state: dict) -> None:
        """상태를 임시 파일에 쓰고 바꿔치기한다(원자적 교체).

        Args:
            state: 저장할 상태.
        """
        self.state.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(self.state)

    def cached_rows(self) -> dict[str, list[dict]]:
        """판정 캐시를 키별로 묶어 읽는다.

        Returns:
            쌍 키 → 캐시 행 목록. 파일이 없으면 빈 dict.
        """
        out: dict[str, list[dict]] = {}
        for row in self._read_jsonl(self.cache):
            out.setdefault(row["key"], []).append(row)
        return out

    def is_cached(self, pair: dict, rows: dict[str, list[dict]]) -> bool:
        """이 쌍의 현재 입력을 판정한 유효한 캐시 행이 있는지.

        Args:
            pair: 쌍 행.
            rows: :meth:`cached_rows` 결과.

        Returns:
            :func:`cache_row_valid` 인 행이 하나라도 있으면 True.
        """
        return any(cache_row_valid(r, pair, self.model, self.addendum) for r in rows.get(pair["key"], []))

    def _estimate(self, requests: Sequence[Mapping[str, Any]]) -> CostEstimate:
        """이 판정기 설정으로 :func:`estimate_cost`.

        Args:
            requests: 배치 요청 목록.

        Returns:
            :func:`estimate_cost` 결과.
        """
        return estimate_cost(requests, self.chars_per_token, self.est_output_tokens, self.cache_hit_rate)

    def _sibling(self, suffix: str) -> Path:
        """상태 파일 옆 런 파일: ``<run>.state.json`` → ``<run><suffix>`` (옛 이름 ``x.json`` → ``x<suffix>``).

        Args:
            suffix: 붙일 접미사(예 ``".usage.jsonl"``).

        Returns:
            같은 디렉터리의 런 파일 경로.
        """
        name = self.state.name
        base = name[: -len(".state.json")] if name.endswith(".state.json") else self.state.stem
        return self.state.with_name(base + suffix)

    @property
    def usage_log(self) -> Path:
        """결과별 실제 과금 usage — ``{key, batch_id, result, usage}`` 한 줄씩."""
        return self._sibling(".usage.jsonl")

    def failure_counts(self) -> Counter[str]:
        """쌍별 판정 시도 실패 횟수 — 서로 다른 배치만 센다, 계정 거절은 빼고(:func:`counts_as_attempt`).

        Returns:
            쌍 키 → 실패한 서로 다른 배치 수.
        """
        if not self.errors.exists():
            return Counter()
        seen = {
            (r["key"], r.get("batch_id"))
            for r in self._read_jsonl(self.errors)
            if counts_as_attempt(r)
        }
        return Counter(key for key, _ in seen)

    def _append(self, path: Path, row: dict) -> None:
        """JSONL 파일에 한 행을 덧붙인다(디렉터리가 없으면 만든다).

        Args:
            path: JSONL 파일.
            row: 덧붙일 행.
        """
        append_jsonl(path, [row])

    # --- HTTP -----------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        """Anthropic API 요청 헤더.

        Returns:
            키·버전·content-type 헤더.

        Raises:
            RuntimeError: API 키가 없을 때.
        """
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set (set -a; . <.env>; set +a)")
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _http(self, method: str, url: str, **kw: Any) -> httpx.Response:
        """멱등 요청 — 429·5xx·전송 오류(타임아웃·끊김)는 지수 대기로 최대 5번 재시도한다(배치 생성에는 쓰지 않는다).

        Args:
            method: HTTP 메서드.
            url: 요청 URL.
            **kw: ``httpx.Client.request`` 에 넘길 인자(``json``·``params`` 등).

        Returns:
            성공 응답.

        Raises:
            httpx.HTTPStatusError: 재시도 뒤에도 오류 상태이거나 재시도 대상이 아닌 오류 상태일 때.
            httpx.TransportError: 마지막 시도도 전송 오류로 끝났을 때.
            RuntimeError: API 키가 없을 때.
        """
        delay = JUDGE_HTTP.backoff_base_s
        for attempt in range(JUDGE_HTTP.max_attempts):
            last = attempt == JUDGE_HTTP.max_attempts - 1
            try:
                resp = self.client.request(method, url, headers=self._headers(), timeout=JUDGE_HTTP.timeout_s, **kw)
            except httpx.TransportError as exc:
                # 몇 시간짜리 폴링이 순간 끊김 한 번에 죽지 않게 한다. 여기 오는 요청은 전부 멱등이다.
                if last:
                    raise
                why = type(exc).__name__
            else:
                if resp.status_code not in JUDGE_HTTP.retry_statuses or last:
                    resp.raise_for_status()
                    return resp
                why = f"HTTP {resp.status_code}"
            self.log(f"{why} on {method} {url} -- retry in {delay:.0f}s")
            self.sleep(delay)
            delay = min(delay * JUDGE_HTTP.backoff_factor, JUDGE_HTTP.backoff_max_s)
        raise AssertionError("unreachable")

    def count_tokens(self, req: Mapping[str, Any]) -> int:
        """요청 입력 토큰 수를 무료 ``count_tokens`` 엔드포인트로 잰다(``--calibrate``).

        Args:
            req: 배치 요청.

        Returns:
            입력 토큰 수.

        Raises:
            httpx.HTTPStatusError: API 오류.
        """
        p = req["params"]
        body = {"model": p["model"], "system": p["system"], "messages": p["messages"]}
        return int(
            self._http("POST", f"{API}/v1/messages/count_tokens", json=body).json()["input_tokens"]
        )

    @property
    def batches_log(self) -> Path:
        """생성된 배치 id 를 바로 남기는 로그 ``<run>.batches.log``."""
        return self._sibling(".batches.log")

    def submit(self, requests: Sequence[Mapping[str, Any]], keys: dict[str, str], chunk: int) -> str:
        """Create one batch. Exactly one POST: a create is billable, so it is never retried.

        A 5xx or transport error leaves it unknown whether the batch exists: the
        attempt is recorded in the state (`uncertain_submits`) and in the
        batches log, and `SubmitUncertain` is raised. A rerun lists recent
        batches before submitting that chunk again (`_resolve_uncertain`).

        A 429 is a rejection (nothing created), so it is waited out and retried up to
        :data:`CREATE_429_RETRIES` times.

        Args:
            requests: 이 청크의 배치 요청.
            keys: custom_id → 쌍 키.
            chunk: 청크 번호.

        Returns:
            생성된 배치 id.

        Raises:
            SubmitUncertain: 5xx·전송 오류로 생성 여부를 모를 때.
            httpx.HTTPStatusError: 그 밖의 4xx(생성 안 됨) 또는 재시도를 다 쓴 429.
            RuntimeError: API 키가 없을 때.
        """
        attempted_at = dt.datetime.now(dt.UTC).isoformat()
        custom_ids = {r["custom_id"]: keys[r["custom_id"]] for r in requests}
        hashes = {r["custom_id"]: request_input_hash(r) for r in requests}
        headers = self._headers()  # 키가 없으면 여기서 멈춘다 — 시도로 적지 않는다
        # POST 전에 적는다: 응답을 받기 전에 죽으면(Ctrl-C·OOM) 배치가 생겼는지 모른다. 거절이면 지운다.
        self._set_uncertain(chunk, {
            "chunk": chunk, "requests": len(custom_ids), "attempted_at": attempted_at,
            "error": "no recorded response (interrupted?)", "custom_ids": custom_ids, "input_hashes": hashes,
        })
        delay = CREATE_429_DELAY
        for attempt in range(CREATE_429_RETRIES + 1):
            try:
                resp = self.client.request(
                    "POST",
                    f"{API}/v1/messages/batches",
                    headers=headers,
                    timeout=JUDGE_CREATE_HTTP.timeout_s,
                    json={"requests": requests},
                )
            except httpx.TransportError as exc:
                self._uncertain(
                    chunk, custom_ids, hashes, attempted_at, f"{type(exc).__name__}: {exc}"
                )
                raise AssertionError("unreachable") from exc
            if resp.status_code >= 500:
                self._uncertain(chunk, custom_ids, hashes, attempted_at, f"HTTP {resp.status_code}")
            if resp.status_code != 429 or attempt == CREATE_429_RETRIES:
                break
            wait = retry_after_seconds(resp, delay)
            self.log(f"HTTP 429 creating chunk {chunk} -- retry in {wait:.0f}s")
            self.sleep(wait)
            delay = min(delay * 2, CREATE_429_MAX_DELAY)
        if resp.status_code >= 400:
            self._set_uncertain(chunk, None)  # rejected: nothing was created
        resp.raise_for_status()
        batch = resp.json()
        self._record_batch(batch["id"], chunk, custom_ids, hashes)
        return batch["id"]

    def _record_batch(
        self, batch_id: str, chunk: int, custom_ids: dict[str, str], hashes: dict[str, str]
    ) -> None:
        """생성된 배치를 배치 로그에 먼저, 그다음 상태에 기록하고 그 청크의 불확실 기록을 지운다.

        Args:
            batch_id: 배치 id.
            chunk: 청크 번호.
            custom_ids: custom_id → 쌍 키.
            hashes: custom_id → 제출한 입력 해시.
        """
        now = dt.datetime.now(dt.UTC).isoformat()
        # the batch is billable from here: log its id before anything else can fail
        self._append(
            self.batches_log,
            {"id": batch_id, "chunk": chunk, "requests": len(custom_ids), "submitted_at": now},
        )
        state = self._load_state()
        state["batches"].append(
            {
                "id": batch_id,
                "chunk": chunk,
                "custom_ids": custom_ids,
                "input_hashes": hashes,
                "submitted_at": now,
                "processed": False,
            }
        )
        self._save_state(self._without_uncertain(state, chunk))
        self.log(f"submitted batch {batch_id} chunk {chunk} ({len(custom_ids)} requests)")

    @staticmethod
    def _without_uncertain(state: dict, chunk: int) -> dict:
        """상태에서 그 청크의 불확실 기록을 뺀다(남은 것이 없으면 칸도 지운다).

        Args:
            state: 상태(제자리로 바뀐다).
            chunk: 청크 번호.

        Returns:
            같은 ``state``.
        """
        pending = [u for u in state.get("uncertain_submits", []) if u["chunk"] != chunk]
        state.pop("uncertain_submits", None)
        if pending:
            state["uncertain_submits"] = pending
        return state

    def _set_uncertain(self, chunk: int, entry: UncertainSubmit | None) -> None:
        """그 청크의 불확실 기록을 ``entry`` 로 바꿔 저장한다.

        Args:
            chunk: 청크 번호.
            entry: 새 기록. ``None`` 이면 지우기만 한다.
        """
        state = self._without_uncertain(self._load_state(), chunk)
        if entry is not None:
            state.setdefault("uncertain_submits", []).append(entry)
        self._save_state(state)

    def _uncertain(
        self,
        chunk: int,
        custom_ids: dict[str, str],
        hashes: dict[str, str],
        attempted_at: str,
        error: str,
    ) -> None:
        """생성 여부를 모르는 시도를 배치 로그·상태(``uncertain_submits``)에 남기고 항상 예외를 던진다.

        Args:
            chunk: 청크 번호.
            custom_ids: custom_id → 쌍 키.
            hashes: custom_id → 입력 해시.
            attempted_at: 시도 시각(ISO, UTC).
            error: 오류 설명.

        Raises:
            SubmitUncertain: 항상 — 후보 배치 목록을 메시지에 담는다.
        """
        entry: UncertainSubmit = {
            "chunk": chunk,
            "requests": len(custom_ids),
            "attempted_at": attempted_at,
            "error": error,
            "custom_ids": custom_ids,
            "input_hashes": hashes,
        }
        self._append(
            self.batches_log,
            {
                "uncertain": True,
                **{k: v for k, v in entry.items() if k not in ("custom_ids", "input_hashes")},
            },
        )
        self._set_uncertain(chunk, entry)
        candidates = self._candidates(entry)
        raise SubmitUncertain(self._uncertain_message(entry, candidates))

    def _candidates(self, entry: UncertainSubmit) -> list[str] | None:
        """Unknown recent batches that could be this create (None if listing failed).

        Args:
            entry: ``uncertain_submits`` 항목(``attempted_at``·``requests``).

        Returns:
            상태에 없고, 시도 시각 − :data:`UNCERTAIN_SKEW` 이후 생성됐고, 요청 수가 같은 배치 id 목록.
            목록 조회가 실패하면 ``None``.
        """
        try:
            listed = self._http("GET", f"{API}/v1/messages/batches", params={"limit": 100}).json()
        except (httpx.HTTPError, ValueError) as exc:
            self.log(f"listing batches failed: {exc}")
            return None
        known = {b["id"] for b in self._load_state().get("batches", [])} | self._batch_ids_elsewhere()
        out = []
        for b in listed.get("data") or []:
            total = sum((b.get("request_counts") or {}).values())
            if b.get("id") in known or self._predates(b, entry):
                continue
            if total == entry["requests"]:
                out.append(b["id"])
        return out

    @staticmethod
    def _predates(batch: Mapping[str, Any], entry: UncertainSubmit) -> bool:
        """배치가 그 생성 시도보다 먼저(시계 오차 :data:`UNCERTAIN_SKEW` 를 빼고) 만들어졌는가 — 그러면 그 시도의 배치가 아니다.

        Args:
            batch: API 의 배치 객체(``created_at``).
            entry: ``uncertain_submits`` 항목(``attempted_at``).

        Returns:
            먼저 만들어졌으면 ``True``. ``created_at`` 이 없거나 읽을 수 없으면 ``False``.
        """
        try:
            created = dt.datetime.fromisoformat(str(batch["created_at"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            return False
        return created < dt.datetime.fromisoformat(entry["attempted_at"]) - UNCERTAIN_SKEW

    def _uncertain_message(self, entry: UncertainSubmit, candidates: list[str] | None) -> str:
        """:class:`SubmitUncertain` 메시지 — 무엇이 실패했고 어떻게 복구하는지.

        Args:
            entry: ``uncertain_submits`` 항목.
            candidates: :meth:`_candidates` 결과.

        Returns:
            메시지 문자열.
        """
        if candidates is None:
            found = "could not list batches"
        elif candidates:
            found = f"unrecorded batch(es) that may be it: {', '.join(candidates)}"
        else:
            found = "no matching batch listed"
        return (
            f"batch create for chunk {entry['chunk']} ({entry['requests']} requests) at "
            f"{entry['attempted_at']} failed with {entry['error']} and was NOT retried; {found}. "
            f"Check GET /v1/messages/batches and {self.batches_log}. If a batch was created, "
            "record it with --adopt-batch ID; otherwise rerun (it resubmits only if no "
            "matching batch is listed)."
        )

    def _resolve_uncertain(self, chunk: int) -> None:
        """Before resubmitting a chunk whose create was uncertain: refuse if a batch may exist.

        Args:
            chunk: 다시 제출할 청크 번호.

        Raises:
            SubmitUncertain: 후보 배치가 있거나 목록 조회에 실패했을 때.
        """
        entry = next(
            (u for u in self._load_state().get("uncertain_submits", []) if u["chunk"] == chunk),
            None,
        )
        if entry is None:
            return
        candidates = self._candidates(entry)
        if candidates is None or candidates:
            raise SubmitUncertain(self._uncertain_message(entry, candidates))
        self.log(f"chunk {chunk}: no batch from the failed create is listed -- resubmitting")

    @_one_at_a_time
    def adopt_batch(self, batch_id: str) -> None:
        """Record an existing batch for the uncertain create it belongs to (matched by size and creation time).

        Args:
            batch_id: 채택할 배치 id.

        Raises:
            ValueError: 이미 기록된 배치이거나, 요청 수가 맞고 배치보다 먼저 시도된 불확실 시도가 정확히 하나가 아닐 때.
            httpx.HTTPStatusError: 배치 조회 실패.
        """
        batch = self._http("GET", f"{API}/v1/messages/batches/{batch_id}").json()
        total = sum((batch.get("request_counts") or {}).values())
        state = self._load_state()
        if batch_id in {b["id"] for b in state.get("batches", [])}:
            raise ValueError(f"{batch_id} is already recorded")
        if batch_id in self._batch_ids_elsewhere():
            raise ValueError(f"{batch_id} belongs to another run in {self.state.parent}")
        matches = [u for u in state.get("uncertain_submits", []) if u["requests"] == total and not self._predates(batch, u)]
        if len(matches) != 1:
            raise ValueError(
                f"{batch_id} has {total} requests: {len(matches)} uncertain create(s) match"
            )
        u = matches[0]
        self._record_batch(batch_id, u["chunk"], u["custom_ids"], u["input_hashes"])

    def wait(self, batch_id: str, first: float = 30.0, cap: float = 600.0) -> dict:
        """배치가 ``ended`` 가 될 때까지 폴링한다(간격 ×1.5, 상한 ``cap``).

        Args:
            batch_id: 배치 id.
            first: 첫 대기 초.
            cap: 최대 대기 초.

        Returns:
            끝난 배치 객체.

        Raises:
            httpx.HTTPStatusError: 조회 실패.
        """
        delay = first
        while True:
            batch = self._http("GET", f"{API}/v1/messages/batches/{batch_id}").json()
            if batch["processing_status"] == "ended":
                return batch
            self.log(
                f"batch {batch_id}: {batch['processing_status']} {batch.get('request_counts', '')}"
            )
            self.sleep(delay)
            delay = min(delay * 1.5, cap)

    def collect(self, entry: BatchStateEntry) -> tuple[int, int]:
        """Poll one state entry to completion and write its results. -> (succeeded, failed).

        순서: 결과를 전부 메모리에 모은 뒤 **판정 원장(DB)에 먼저** 쓰고(``ledger`` 가 있으면), 그다음 JSONL
        작업 상태(캐시·오류·usage)를 붙이고 배치를 처리 완료로 표시한다. DB 쓰기가 실패하면 예외가 그대로 올라가고
        배치는 미처리로 남는다 — 다시 돌리면 다시 수집한다(파일만 성공한 척하지 않는다).
        원장의 judged_at = 배치 종료 시각(``ended_at`` — 결과를 알 수 있게 된 시각), judged_at_exact TRUE.

        Args:
            entry: 상태의 배치 항목(``id``·``custom_ids``·``input_hashes``).

        Returns:
            ``(캐시에 쓴 성공 수, 실패 수)``.

        Raises:
            Exception: 원장 쓰기(``ledger.record``) 실패를 그대로 올린다(예 ``UnmappedKeys``·DB 오류) —
                파일·상태는 건드리지 않는다.
            ValueError: 결과는 있는데 이 항목의 custom_id 가 하나도 없을 때 — 다른 작업의 배치를 채택한 것이다.
            httpx.HTTPStatusError: 배치 조회·결과 다운로드 실패.
        """
        batch = self.wait(entry["id"])
        text = self._http("GET", batch["results_url"]).text
        ended = batch.get("ended_at")
        judged_at = (
            dt.datetime.fromisoformat(str(ended).replace("Z", "+00:00")) if ended else dt.datetime.now(dt.UTC)
        )
        keys = entry["custom_ids"]
        hashes = entry.get("input_hashes") or {}
        ok = bad = 0
        seen = set()
        usage: dict = {}
        n_usage = n_cache_read = 0
        cache_rows: list[dict] = []
        error_rows: list[dict] = []
        usage_rows: list[dict] = []
        ledger_rows: list[dict] = []

        def to_ledger(key: str, cid: str, u: dict | None, *, output: dict | None = None, error: str | None = None) -> None:
            """원장 행 하나를 ``ledger_rows`` 에 쌓는다(입력 해시가 없는 옛 항목은 건너뛴다).

            Args:
                key: 쌍 키.
                cid: custom_id.
                u: 결과 usage 또는 ``None``.
                output: 판정 결과(v2 필드 + score) — 성공일 때.
                error: 오류 설명 — 실패일 때.
            """
            h = hashes.get(cid)
            if h is None:  # 해시 이전 상태 파일 — 무엇을 판정했는지 모르니 원장에 넣지 않는다
                return
            ledger_rows.append({"key": key, "input_hash": h, "output": output, "error": error,
                                "batch_id": entry["id"], "judged_at": judged_at, "judged_at_exact": True,
                                "usage": u})

        for line in text.split("\n"):  # splitlines 는 JSON 문자열 안의 U+2028·U+0085 에서도 자른다
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row["custom_id"]
            key = keys.get(cid)
            if key is None:
                continue
            seen.add(cid)
            result = row.get("result") or {}
            # 과금은 응답이 있는 모든 결과(스키마 오류 포함)에 붙는다 — 측정은 파싱 전에 한다.
            u = (result.get("message") or {}).get("usage")
            if u:
                add_usage(usage, u)
                n_usage += 1
                n_cache_read += bool(u.get("cache_read_input_tokens"))
                usage_rows.append(
                    {"key": key, "batch_id": entry["id"], "result": result.get("type"),
                     "usage": {k: int(u.get(k) or 0) for k in USAGE_FIELDS}}
                )
            if result.get("type") != "succeeded":
                err = {"key": key, "reason": result.get("type") or "unknown", "detail": result.get("error"),
                       "batch_id": entry["id"]}
                error_rows.append(err)
                if counts_as_attempt(err):  # 계정 거절(크레딧·인증)은 판정 시도가 아니다 — 원장에 넣지 않는다
                    to_ledger(key, cid, u, error=f"{err['reason']}: {json.dumps(err['detail'], ensure_ascii=False)}")
                bad += 1
                continue
            blocks = (result.get("message") or {}).get("content") or []
            content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            try:
                features = parse_features(content)
            except SchemaError as exc:
                error_rows.append({"key": key, "reason": "schema", "detail": str(exc), "batch_id": entry["id"]})
                to_ledger(key, cid, u, error=f"schema: {exc}")
                bad += 1
                continue
            cached: dict = {"key": key}
            # the hash of the input actually submitted (entries from before hashing have none)
            if (h := hashes.get(cid)) is not None:
                cached["input_hash"] = h
            cached["v2"] = {**asdict(features), "score": features.score()}
            cache_rows.append(cached)
            to_ledger(key, cid, u, output=cached["v2"])
            ok += 1
        if keys and not seen and text.strip():
            # 그대로 두면 모든 쌍이 missing_result 로 적혀 시도 횟수를 하나씩 태우고 청크가 끝난 것으로 표시된다.
            raise ValueError(f"batch {entry['id']}: none of its results belong to chunk {entry['chunk']} -- wrong batch adopted?")
        for cid in set(keys) - seen:
            error_rows.append({"key": keys[cid], "reason": "missing_result", "detail": None, "batch_id": entry["id"]})
            to_ledger(keys[cid], cid, None, error="missing_result: null")
            bad += 1
        if self.ledger is not None:
            counts = self.ledger.record(ledger_rows)  # 실패하면 여기서 예외 — 아래 파일·상태는 건드리지 않는다
            self.log(f"batch {entry['id']}: ledger {self.ledger.spec.judge} {counts}")
        append_jsonl(self.cache, cache_rows)
        append_jsonl(self.errors, error_rows)
        append_jsonl(self.usage_log, usage_rows)
        state = self._load_state()
        model = (state.get("run") or {}).get("model", self.model)
        measured = usage_cost(usage, model)
        for b in state["batches"]:
            if b["id"] == entry["id"]:
                b["processed"] = True
                b["usage"] = {**usage, "results_with_usage": n_usage, "results_with_cache_read": n_cache_read}
                b["measured_usd"] = measured
        self._save_state(state)
        self._last_usage = {**usage, "results_with_usage": n_usage, "results_with_cache_read": n_cache_read}
        self.log(
            f"batch {entry['id']}: {ok} cached, {bad} failed; billed {usage} "
            f"(cache_read on {n_cache_read}/{n_usage}) = ${measured:.4f} measured"
        )
        return ok, bad

    def _bank_usage(self, summary: dict) -> None:
        """방금 collect 한 배치의 실제 usage 를 요약에 더한다(측정 금액 포함).

        Args:
            summary: 실행 요약(``usage``·``measured_usd`` 가 제자리로 갱신된다).
        """
        u = getattr(self, "_last_usage", None) or {}
        total = summary.setdefault("usage", {})
        for k, v in u.items():
            total[k] = total.get(k, 0) + v
        model = (self._load_state().get("run") or {}).get("model", self.model)
        summary["measured_usd"] = usage_cost(total, model)
        self._last_usage = {}

    # --- orchestration ------------------------------------------------------------

    def _check_ledger_judge(self, run: Mapping[str, Any]) -> None:
        """저장된 런의 judge 와 원장에 적을 judge 가 같은지 본다.

        요청은 저장된 런의 정의로 나갔는데 원장 이름은 오늘의 CLI 플래그에서 온다. 어긋나면 판정이 다른 judge 로 적히고,
        원장은 성공 행을 덮어쓰지 않으므로 다시 돌려도 고쳐지지 않는다.

        Args:
            run: 상태의 ``run``.

        Raises:
            ValueError: 두 judge 가 다를 때.
        """
        if self.ledger is None or not run:
            return
        stored = judge_spec(run["model"], run.get("system_addendum", self.addendum))
        if stored.judge != self.ledger.spec.judge:
            raise ValueError(
                f"stored run is judge {stored.judge}, but this call would record {self.ledger.spec.judge} "
                "-- rerun with the run's own --model/--system-addendum flags"
            )

    @_one_at_a_time
    def collect_pending(self) -> dict:
        """Collect every batch not processed yet; submit nothing.

        For a run stopped by something a resubmit cannot fix (credit exhausted,
        a pricing surprise): the batches already created are paid for, so their
        results are banked, while the unsubmitted chunks stay unsubmitted and
        the run stays incomplete for a later resume.

        Returns:
            요약 ``{"resumed", "submitted", "succeeded", "failed", "collect_only", "usage", "measured_usd"}``.

        Raises:
            ValueError: 저장된 런의 judge 가 원장에 적을 judge 와 다를 때.
        """
        self._check_ledger_judge(self._load_state().get("run") or {})
        summary: dict = {
            "resumed": 1,
            "submitted": 0,
            "succeeded": 0,
            "failed": 0,
            "collect_only": True,
        }
        for entry in [b for b in self._load_state()["batches"] if not b["processed"]]:
            ok, bad = self.collect(entry)
            self._bank_usage(summary)
            summary["succeeded"] += ok
            summary["failed"] += bad
        return summary

    @_one_at_a_time
    def run(
        self,
        pairs: list[dict],
        *,
        sample: int,
        stratify: list[str],
        seed: int,
        dry_run: bool = False,
        calibrate: int = 0,
        new_run: bool = False,
        collect_only: bool = False,
        max_submit: int | None = None,
    ) -> dict:
        """Draw + persist a sample, submit its chunks, collect. Reruns continue the stored run.

        State `run` holds the chosen keys and chunking (written before the first
        submit). A rerun with an incomplete run submits only chunks that have no
        batch yet and collects unprocessed batches -- the CLI's sample/seed are
        ignored then. A completed run blocks a fresh sample unless `new_run`.
        `collect_only` banks the batches already created and submits nothing.
        `max_submit` caps how many chunks this invocation submits (the Batch API
        caps requests in flight at ~100k): the wave is collected, the run stays
        incomplete, and the next invocation submits the next wave.

        Args:
            pairs: 쌍 행 전체.
            sample: 표본 크기.
            stratify: 층 필드.
            seed: 표본 시드.
            dry_run: 추정만 하고 제출하지 않는다.
            calibrate: N 개 표본 요청으로 chars/token 을 잰다(무료 count_tokens).
            new_run: 끝난 런이 있어도 새 표본을 뽑는다.
            collect_only: 이미 만든 배치만 수집한다(:meth:`collect_pending`).
            max_submit: 이번 실행에서 제출할 청크 수 상한.

        Returns:
            실행 요약(제출·성공·실패 수, 추정, 측정 usage 등).

        Raises:
            BudgetExceeded: 추정(또는 재개 때 남은 청크 추정)이 예산을 넘을 때.
            SubmitUncertain: 배치 생성 여부를 모를 때.
            KeyError: 재개할 저장 표본의 키가 ``pairs`` 에 없을 때.
        """
        summary: dict = {"resumed": 0, "submitted": 0, "succeeded": 0, "failed": 0}
        if collect_only:
            return self.collect_pending()
        state = self._load_state()
        run = state.get("run")
        if run and not run.get("completed"):
            if dry_run:
                self.log(f"incomplete run in {self.state} -- a real run resumes it")
                summary["pending_run"] = True
                return summary
            summary["resumed"] = 1
            self.log(f"resuming stored run (seed {run['seed']}, {len(run['keys'])} keys)")
            return self._finish(run, {p["key"]: p for p in pairs}, summary, max_submit=max_submit)
        if run and not new_run:
            self.log(f"completed run in {self.state}; pass --new-run to draw a fresh sample")
            summary["refused"] = True
            return summary

        cached = self.cached_rows()
        failures = self.failure_counts()
        in_flight = self._keys_in_flight_elsewhere()
        unique = {p["key"]: p for p in pairs}
        unjudged = {k: p for k, p in unique.items() if not self.is_cached(p, cached)}
        todo = [p for k, p in unjudged.items() if failures[k] < MAX_ATTEMPTS and k not in in_flight]
        summary["given_up"] = sum(failures[k] >= MAX_ATTEMPTS for k in unjudged)
        summary["in_flight_elsewhere"] = sum(k in in_flight for k in unjudged)
        if summary["given_up"] or summary["in_flight_elsewhere"]:
            self.log(f"skipping {summary['given_up']} pair(s) that failed {MAX_ATTEMPTS} times and "
                     f"{summary['in_flight_elsewhere']} already submitted by another run")
        # Pre-LLM filter (off by default -- the pair builder already filtered): drop pairs
        # that can never be an event before they cost anything. `related_n` comes from the
        # pairs file; without it the fan-out/index rules are inert (None = unknown).
        kept = (
            todo
            if self.prefilter is None
            else [p for p in todo if keep_pair(p.get("title"), p.get("related_n"), self.prefilter)]
        )
        prefiltered = len(todo) - len(kept)
        if prefiltered:
            self.log(f"prefilter skipped {prefiltered} of {len(todo)} eligible pairs")
        summary["prefiltered"] = prefiltered
        todo = kept
        chosen = stratified_sample(todo, sample, stratify, seed)
        requests = [build_request(p, self.model, self.addendum, self.cache_system) for p in chosen]
        if calibrate and requests:  # count_tokens is free: also in --dry-run
            probe = random.Random(seed).sample(requests, min(calibrate, len(requests)))
            ratio = sum(_chars(r) for r in probe) / sum(self.count_tokens(r) for r in probe)
            self.chars_per_token = ratio / 1.1  # 10% safety margin
            self.log(f"calibrated chars/token {ratio:.3f} -> using {self.chars_per_token:.3f}")
        est = self._estimate(requests)
        summary.update(
            {
                "pairs": len(unique),
                "cached": len(unique) - len(unjudged),
                "eligible": len(todo),
                "sample": len(requests),
                "estimate": est,
            }
        )
        self.log(
            f"pairs {len(unique)}, eligible {len(todo)}, sample {len(requests)}; "
            f"estimate {est['input_tokens']:,} in + {est['output_tokens']:,} out tokens "
            f"(system {est['cached_system_tokens']:,} cached) = ${est['usd']:.2f} ESTIMATE (batch-discounted) "
            f"vs budget ${self.budget_usd:.2f}"
        )
        if dry_run:
            summary["over_budget"] = est["usd"] > self.budget_usd
            return summary
        if est["usd"] > self.budget_usd:
            raise BudgetExceeded(f"estimate ${est['usd']:.2f} > budget ${self.budget_usd:.2f}")
        if not chosen:
            self.log("nothing to judge")
            return summary
        keys = [p["key"] for p in chosen]
        run = {
            "seed": seed,
            "sample": sample,
            "stratify": stratify,
            "model": self.model,
            "system_addendum": self.addendum,
            "cache_system": self.cache_system,
            "prefilter": None if self.prefilter is None else self.prefilter.describe(),
            "estimate": est,
            "budget_usd": self.budget_usd,
            "keys": keys,
            "chunks": [keys[i : i + self.chunk] for i in range(0, len(keys), self.chunk)],
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "completed": False,
        }
        history = state.get("history", [])
        if state.get("run"):
            history.append({"run": state["run"], "batches": state["batches"]})
        self._save_state({"run": run, "batches": [], "history": history})
        return self._finish(run, unique, summary, max_submit=max_submit)

    def _other_states(self) -> list[dict]:
        """같은 폴더에 있는 다른 런의 상태들.

        Returns:
            상태 dict 목록.
        """
        return [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(self.state.parent.glob("*.state.json")) if p != self.state]

    def _batch_ids_elsewhere(self) -> set[str]:
        """다른 런이 기록한 배치 id(끝난 런의 ``history`` 포함) — 이 런의 불확실한 생성일 수 없다.

        Returns:
            배치 id 집합.
        """
        return {b["id"] for state in self._other_states()
                for part in (state, *state.get("history", [])) for b in part.get("batches", [])}

    def _keys_in_flight_elsewhere(self) -> set[str]:
        """다른 런이 제출하고 아직 수집하지 않은 쌍 키 — 다시 제출하면 같은 판정을 두 번 산다.

        Returns:
            쌍 키 집합.
        """
        return {key for state in self._other_states() for b in state.get("batches", [])
                if not b.get("processed") for key in b["custom_ids"].values()}

    def _finish(
        self,
        run: dict,
        by_key: dict[str, dict],
        summary: dict,
        *,
        max_submit: int | None = None,
    ) -> dict:
        """저장된 런의 남은 청크를 제출하고(``max_submit`` 까지) 미처리 배치를 수집한다.

        재개는 오늘의 CLI 플래그가 아니라 저장된 런이 고른 것(보충·캐싱·모델)을 그대로 보낸다.

        Args:
            run: 상태의 ``run``.
            by_key: 쌍 키 → 쌍 행.
            summary: 실행 요약(제자리로 갱신되어 반환된다).
            max_submit: 이번 실행에서 제출할 청크 수 상한.

        Returns:
            갱신된 ``summary``(``chunks_left`` 포함).

        Raises:
            KeyError: 저장 표본의 키가 ``by_key`` 에 없을 때.
            ValueError: 저장된 런의 모델·보충이 원장에 적을 judge 와 다를 때.
            BudgetExceeded: 남은 청크 추정이 현재 예산을 넘을 때.
            SubmitUncertain: 배치 생성 여부를 모를 때.
        """
        self._check_ledger_judge(run)
        submitted = {b["chunk"] for b in self._load_state()["batches"]}
        cached = self.cached_rows()
        judged: set[int] = set()  # 다른 런이 그 사이 다 판정한 청크 — 보낼 것이 없다
        in_flight = self._keys_in_flight_elsewhere()
        held = 0  # 다른 런이 제출해 둔 쌍이 든 청크 — 그 런을 수집할 때까지 미룬다
        remaining: list[tuple[int, list[str], list[BatchRequest]]] = []
        for i, chunk_keys in enumerate(run["chunks"]):
            if i in submitted:
                continue
            missing = [k for k in chunk_keys if k not in by_key]
            if missing:
                raise KeyError(
                    f"{len(missing)} stored sample key(s) not in --pairs, e.g. {missing[0]}"
                )
            # a resume sends exactly what the stored run chose (addendum, caching), not today's CLI flags
            addendum = run.get("system_addendum", self.addendum)
            cache_system = run.get("cache_system", self.cache_system)
            left_keys = [k for k in chunk_keys
                         if not any(cache_row_valid(r, by_key[k], run["model"], addendum) for r in cached.get(k, []))]
            if not left_keys:
                judged.add(i)
                continue
            if not in_flight.isdisjoint(left_keys):
                held += 1
                continue
            reqs = [build_request(by_key[k], run["model"], addendum, cache_system) for k in left_keys]
            remaining.append((i, left_keys, reqs))
        if remaining:
            est = self._estimate([r for *_, reqs in remaining for r in reqs])
            self.log(
                f"run original estimate ${run['estimate']['usd']:.2f} under budget "
                f"${run['budget_usd']:.2f}; remaining {len(remaining)}/{len(run['chunks'])} "
                f"chunk(s) estimate ${est['usd']:.2f} vs current budget ${self.budget_usd:.2f}"
            )
            summary["remaining_estimate"] = est
            # a resume spends real money too: check the unsubmitted part against today's budget
            if est["usd"] > self.budget_usd:
                raise BudgetExceeded(
                    f"remaining estimate ${est['usd']:.2f} > budget ${self.budget_usd:.2f}"
                )
        if held:
            self.log(f"{held} chunk(s) wait for pairs another run has submitted -- collect that run, then rerun")
        wave = remaining if max_submit is None else remaining[:max_submit]
        if len(wave) < len(remaining):
            self.log(f"submitting {len(wave)} of {len(remaining)} remaining chunk(s) this wave")
        if self.ledger is not None and wave:
            # 원장에 못 적을 쌍이면 돈을 쓰기 전에 멈춘다 — 배치가 끝난 뒤에 알면 그 배치는 영영 못 적는다.
            self.ledger.preflight([k for _, chunk_keys, _ in wave for k in chunk_keys])
        for i, chunk_keys, reqs in wave:
            self._resolve_uncertain(i)
            self.submit(reqs, {custom_id_of(k): k for k in chunk_keys}, i)
            summary["submitted"] += 1
        del remaining, wave  # the requests are large: free them before the long poll
        for entry in [b for b in self._load_state()["batches"] if not b["processed"]]:
            ok, bad = self.collect(entry)
            self._bank_usage(summary)
            summary["succeeded"] += ok
            summary["failed"] += bad
        state = self._load_state()
        done = {b["chunk"] for b in state["batches"]} | judged
        left = [i for i in range(len(run["chunks"])) if i not in done]
        summary["chunks_left"] = len(left)
        if left:
            self.log(f"{len(left)} chunk(s) not submitted yet -- rerun to continue")
        else:
            state["run"]["completed"] = True
        self._save_state(state)
        return summary


def _api_key() -> str | None:
    """``ANTHROPIC_API_KEY`` 환경변수. 키는 찍지 않는다.

    다른 레포의 ``.env`` 를 대신 읽지 않는다 — 어느 키로 과금되는지 부르는 사람이 모르게 된다(감사 L11).

    Returns:
        API 키. 없거나 비었으면 ``None``.
    """
    return load_settings().anthropic_api_key or None


def api_key_for(
    dry_run: bool, calibrate: int, lookup: Callable[[], str | None] = _api_key
) -> str | None:
    """A dry run gets the key only for --calibrate (free count_tokens); it never creates batches.

    Args:
        dry_run: ``--dry-run`` 여부.
        calibrate: ``--calibrate`` 요청 수.
        lookup: 키 조회 함수(테스트 주입용).

    Returns:
        API 키, 또는 키가 필요 없는 dry run 이면 ``None``.
    """
    return lookup() if (not dry_run or calibrate) else None


def main(argv: list[str] | None = None) -> None:
    """CLI 진입점 — 인자를 읽어 :class:`BatchJudge` 를 돌리고 요약 JSON 을 표준 출력에 찍는다.

    Args:
        argv: 명령행 인자. ``None`` 이면 ``sys.argv[1:]``.

    Raises:
        SystemExit: 인자 오류, 모르는 모델, 예산 초과·불확실 생성(``ABORT: ...``).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--budget-usd", type=float)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--stratify", default="month,sector,session")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL, help="claude-haiku-5-5 만(2026-10-12 Haiku 4.5 은퇴)")
    ap.add_argument("--run", default=None,
                    help="런 이름(예: stage2) → judge_runs/<judge>/<run>.state.json. 구간(단계)마다 따로 — 끝난 런은 "
                    "--new-run 없이 새 표본을 막는다")
    ap.add_argument("--cache", type=Path, default=None, help="기본 judge_runs/<judge>/judgments.jsonl")
    ap.add_argument("--errors", type=Path, default=None, help="기본 judge_runs/<judge>/errors.jsonl")
    ap.add_argument("--state", type=Path, default=None, help="기본 judge_runs/<judge>/<run>.state.json")
    ap.add_argument("--chars-per-token", type=float, default=1.0)
    ap.add_argument("--est-output-tokens", type=int, default=200)
    ap.add_argument("--cache-hit-rate", type=float, default=1.0,
                    help="추정용 system 캐시 적중률(첫 요청은 항상 쓰기). 측정치는 결과 usage 에 남는다")
    ap.add_argument("--calibrate", type=int, default=0, help="count_tokens on N sampled requests")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--system-addendum",
        type=Path,
        default=ADDENDUM,
        help="운영 system 뒤에 붙일 보충(기본 = 사전등록 r3). --no-addendum 이면 운영 v2 그대로",
    )
    ap.add_argument("--no-addendum", action="store_true")
    ap.add_argument("--no-cache-system", action="store_true", help="system 프롬프트 캐싱을 끈다")
    ap.add_argument("--prefilter", action="store_true",
                    help="판정 전 필터를 여기서도 적용(기본 끔 — 쌍 생성기가 이미 거른다). 아래 파라미터로 조정")
    add_filter_args(ap)
    ap.add_argument(
        "--adopt-batch",
        default=None,
        help="record an existing batch for a failed (uncertain) create, then resume",
    )
    ap.add_argument(
        "--new-run",
        action="store_true",
        help="draw a fresh sample even though the state file holds a completed run",
    )
    ap.add_argument(
        "--max-submit",
        type=int,
        default=None,
        help="submit at most N chunks this run (Batch API caps ~100k requests in flight)",
    )
    ap.add_argument(
        "--days",
        default=None,
        help="restrict the pairs file to A..B (inclusive) or a comma list of days, so a "
        "partial budget finishes whole days instead of thinning every day",
    )
    ap.add_argument(
        "--collect-only",
        action="store_true",
        help="collect the batches already created and submit nothing (no spend, no --pairs read)",
    )
    args = ap.parse_args(argv)
    if not args.collect_only:  # a collect spends nothing and touches no pair
        missing = [f for f in ("pairs", "budget_usd", "sample") if getattr(args, f) is None]
        if missing:
            ap.error("required unless --collect-only: " + ", ".join(f"--{m}" for m in missing))
    # 2026-10-12 부터 Haiku 5.5 만 — 4.5 판정은 quant-airflow 018 이 legacy 스키마로 보관했다.
    if args.model not in PRICES:
        sys.exit(f"model must be one of {sorted(PRICES)}, got {args.model}")
    addendum = None if args.no_addendum else read_addendum(args.system_addendum)
    spec = judge_spec(args.model, addendum)
    run_dir = RUNS / spec.judge
    if args.state is None and args.run is None:
        ap.error("--run NAME (또는 --state PATH) 이 필요하다")
    state = args.state or run_dir / f"{args.run}.state.json"
    cache = args.cache or run_dir / "judgments.jsonl"
    errors = args.errors or run_dir / "errors.jsonl"

    # --collect-only touches no pair: skip reading the (large) pairs file entirely
    pairs = (
        []
        if args.collect_only
        else [json.loads(line) for line in args.pairs.open() if line.strip()]
    )
    if args.days and not args.collect_only:
        pairs = select_days(pairs, args.days)
        if not pairs:
            ap.error(f"--days {args.days} selects no pair in {args.pairs}")
    with httpx.Client() as client:
        judge = BatchJudge(
            client=client,
            api_key=api_key_for(args.dry_run, args.calibrate),
            model=args.model,
            cache=cache,
            errors=errors,
            state=state,
            budget_usd=args.budget_usd or 0.0,
            chars_per_token=args.chars_per_token,
            est_output_tokens=args.est_output_tokens,
            chunk=args.chunk,
            addendum=addendum,
            cache_system=not args.no_cache_system,
            cache_hit_rate=args.cache_hit_rate,
            prefilter=filter_from_args(args) if args.prefilter else None,
            # 판정 원장(DB)이 정본 — 결과를 모으는 모든 실행이 쓴다. 연결이 안 되면 여기서 실패한다.
            ledger=None if args.dry_run else JudgmentLedger(connect_db(), spec),
        )
        try:
            if args.adopt_batch:
                judge.adopt_batch(args.adopt_batch)
            summary = judge.run(
                pairs,
                sample=args.sample or 0,
                stratify=[f for f in args.stratify.split(",") if f],
                seed=args.seed,
                dry_run=args.dry_run,
                calibrate=args.calibrate,
                new_run=args.new_run,
                collect_only=args.collect_only,
                max_submit=args.max_submit,
            )
        except (BudgetExceeded, SubmitUncertain) as exc:
            sys.exit(f"ABORT: {exc}")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
