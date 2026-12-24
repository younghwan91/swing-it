"""Semantic ground truth for the v2 extraction fields, and Haiku 5.5 prompt evaluation against it.

swing-it 스윙 2호(LLM 지속성) 판정 프롬프트를 정하는 단계. **정답은 주가가 아니라 기사 의미다** — 상위 모델
(Opus 5.5, 자세한 채점표 + 생각)이 기사 내용만 보고 매긴다. 수익 데이터는 이 파일 어디에도 없다.

    # 1) 400쌍 표본(2026-03~09, 연구 구간 밖) — 4.5 판정상 main 260 + 나머지 140, train/val/test
    #    (층화에 쓴 4.5 판정 캐시는 2026-10-12 보관 — tar 에서 풀어 --cache45 로 넘긴다)
    python -m swing_it.news.labelset sample --cache45 .../universe_v2.jsonl
    # 2) 교사 라벨(Opus 5.5)
    python -m swing_it.news.labelset teacher
    # 3) Haiku 5.5 프롬프트 변형 채점 (--split train 으로 고르고, val 은 마지막에 한 번, test 는 한 번만)
    #    (Haiku 4.5 기준선 열은 기본 끔 — --baseline45 면 표본 행에 박힌 v45 와 비교한다)
    python -m swing_it.news.labelset eval --variant v2 --split train

**호출 방식(2026-12, #25).** ``teacher``·``eval`` 은 기본으로 Message Batches API 로 보낸다 — 제출·폴링은
:class:`swing_it.news.judge.BatchJudge` 의 기계를 그대로 쓴다(배치 생성은 POST 한 번, 5xx·전송 오류는 재시도하지 않고
``SubmitUncertain`` 으로 멈춘다 → ``--adopt-batch ID`` 로 기록). 상태는 결과 파일 옆 ``<이름>.state.json``·``.batches.log`` 에
남아 죽으면 같은 명령으로 이어 간다. system 은 ``cache_control`` 블록으로 보낸다(모델이 읽는 텍스트는 평문과 같다).
동기 ``/v1/messages`` 는 ``--sync`` 로만 켜고 경고를 찍는다. 재시도 대상(429·5xx·전송 오류)이 아닌 HTTP 오류는
예외로 멈추고 행을 쓰지 않는다. 결과 행의 실패 사유(``error``)가 ``schema:`` 면 모델이 답한 것이라 다시 묻지 않고(다시 물으면
best-of-n 이 된다) 오답으로 센다. ``api:`` 면 다시 돌릴 때 재시도한다. 사유 없는 옛 None 행은 무엇이었는지 알 수 없다.
기본은 기록된 숫자를 그대로 재현하도록 다시 묻지 않고 실패로 세며, ``--retry-unknown`` 을 주면 재시도한다.

**출처:** daytrade-it ``scripts/eval/persistence_labelset.py`` (브랜치 ``research/news-persistence-judge`` @ ba0662a).
2026-10-08 의 실행 결과(``labelset/sample.jsonl``·``teacher.jsonl``·``runs/*.jsonl``·``runs/summary.jsonl``)는
``data/eval/persistence_swing/labelset/`` 에 사본으로 있다 — 사전등록 수정 1 의 표가 그 숫자다. 바뀐 것: 프롬프트·채점표를 :mod:`swing_it.news.prompt`
에서 읽고, ``sample`` 의 입력(daytrade-it 의 Haiku 4.5 판정 쌍·캐시 — swing-it 으로 옮기지 않았다)을 인자로 받는다.
표본은 이미 뽑혀 있으므로 ``sample`` 을 다시 돌릴 일은 없다(다시 돌리면 같은 seed 로 같은 표본이 나와야 한다).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from swing_it.news.judge import (
    BATCH_DISCOUNT,
    CHUNK,
    MODEL,
    USAGE_FIELDS,
    BatchJudge,
    build_request,
    custom_id_of,
    request_input_hash,
)
from swing_it.news.prompt import (
    _SYSTEM,
    RUBRIC,
    SchemaError,
    build_prompt,
    parse_features,
)
from swing_it.settings import LABELSET_HTTP, load_settings

if TYPE_CHECKING:
    from swing_it.schemas import LabelFields, MessagesRequest

API = "https://api.anthropic.com/v1/messages"
D = Path("data/eval/persistence_swing")
#: ``sample`` 의 입력 — daytrade-it 데이터(이 레포로 옮기지 않았다): 2026-03~09 운영 사전필터 쌍과 Haiku 4.5 판정.
_DT = Path.home() / "git" / "daytrade-it" / "data" / "eval"
PAIRS = _DT / "universe_pairs_n300_prefiltered.jsonl"
#: 표본을 층화한 Haiku 4.5 판정 캐시(``universe_v2.jsonl``)는 2026-10-12 Haiku 5.5 단일화로 이 tar 에 보관됐다.
#: 기본값으로 쓰지 않는다 — ``sample`` 을 다시 돌릴 때만 ``--cache45`` 로 풀어서 넘긴다.
CACHE45_ARCHIVE = Path.home() / "git" / "daytrade-it" / "data" / "legacy" / "haiku45-judgments-2026-10-12.tar.gz"
LABELSET = D / "labelset"
SAMPLE = LABELSET / "sample.jsonl"
TEACHER = LABELSET / "teacher.jsonl"
#: 변형별 채점 결과 ``<variant>_<split>_r<rep>.jsonl`` 과 요약 ``summary.jsonl``.
RUNS = LABELSET / "runs"
FIELDS = ("subject", "persistence", "sentiment_direction", "freshness", "reports_price_move")
#: 교사 모델 — 정답지(기사 의미)를 매기는 상위 모델. 채점 대상(Haiku 5.5)과 다르다.
TEACHER_MODEL = "claude-opus-5-5"
#: ``--sync`` 경고 — 뉴스 LLM 규칙(AGENTS.md「뉴스 LLM 판정」)은 Batch API 가 의무다.
SYNC_WARNING = (
    "경고: --sync 는 동기 /v1/messages 호출이다. 레포 규칙(AGENTS.md「뉴스 LLM 판정」)은 Batch API 를 의무로 한다 "
    "— 배치 할인 50% 를 잃는다. 지연 때문에 꼭 필요할 때만 쓴다."
)


def _key() -> str:
    """API 키를 환경변수에서 읽는다(값은 찍지 않는다).

    Returns:
        ``ANTHROPIC_API_KEY`` 값.

    Raises:
        SystemExit: 환경변수가 없거나 비었을 때.
    """
    k = load_settings().anthropic_api_key
    if not k:
        sys.exit("ANTHROPIC_API_KEY 필요")
    return k


def _post(body: dict) -> dict:
    """Messages API 동기 호출 한 번(``--sync`` 전용). 재시도 대상 상태(429·5xx)·전송 오류·JSON 아닌 본문만
    5·10·15초 쉬고 최대 4번 시도한다(:data:`~swing_it.settings.LABELSET_HTTP`).

    그 밖의 HTTP 오류(400·401·403·404 …)는 곧바로 ``HTTPStatusError`` 로 멈춘다 — 예전에는 오류 JSON 을 그대로
    돌려줘 빈 텍스트가 파싱 실패 행으로 조용히 기록됐다(#25 M3). 401·403(키·권한)은 재시도해도 같으므로 즉시 멈춘다.

    Args:
        body: Messages API 요청 본문.

    Returns:
        2xx 응답 JSON.

    Raises:
        httpx.HTTPStatusError: 재시도 대상이 아닌 오류 상태이거나, 네 번째 시도도 재시도 대상 상태일 때.
        httpx.TransportError: 네 번째 시도도 전송 오류일 때.
        ValueError: 네 번째 시도의 응답이 JSON 이 아닐 때.
        SystemExit: ``ANTHROPIC_API_KEY`` 가 없을 때(:func:`_key`).
    """
    h = {"x-api-key": _key(), "anthropic-version": "2023-06-01", "content-type": "application/json"}
    last = LABELSET_HTTP.max_attempts - 1
    for attempt in range(LABELSET_HTTP.max_attempts):
        try:
            r = httpx.post(API, headers=h, json=body, timeout=LABELSET_HTTP.timeout_s)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in LABELSET_HTTP.retry_statuses or attempt == last:
                raise
        except (httpx.TransportError, ValueError):
            if attempt == last:
                raise
        time.sleep(LABELSET_HTTP.backoff_base_s * (attempt + 1))
    raise AssertionError("unreachable")


def _text(resp: dict) -> str:
    """응답의 text 블록을 이어 붙인다(생각 블록 등은 뺀다).

    Args:
        resp: Messages API 응답 JSON.

    Returns:
        text 블록 문자열을 이은 것(없으면 빈 문자열).
    """
    return "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")


def _rows(path: Path) -> list[dict]:
    """JSONL 파일의 행들(파일이 없으면 빈 목록, 빈 줄은 건너뛴다).

    Args:
        path: JSONL 파일.

    Returns:
        행 목록(파일 순서).
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _cached_system(system: str) -> list[dict[str, Any]]:
    """system 프롬프트를 ``cache_control: ephemeral`` 텍스트 블록 하나로 — :func:`swing_it.news.judge.build_request` 와 같은 모양.

    Args:
        system: 평문 system 프롬프트.

    Returns:
        ``[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]``.
    """
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def _api_error(result: dict) -> str:
    """배치 결과가 ``succeeded`` 가 아닐 때의 실패 사유 — ``api:`` 로 시작한다(다시 돌리면 재시도 대상).

    Args:
        result: 배치 결과 행의 ``result``(``type``·``error``).

    Returns:
        ``"api: <type>: <error JSON 앞 200자>"``.
    """
    detail = json.dumps(result.get("error"), ensure_ascii=False)[:200]
    return f"api: {result.get('type') or 'unknown'}: {detail}"


# --- 호출: Message Batches(기본) · 동기(--sync) ---------------------------------------------


def _client() -> httpx.Client:
    """배치 HTTP 클라이언트 — 시험은 이 함수를 ``httpx.MockTransport`` 클라이언트로 바꿔 끼운다.

    Returns:
        새 ``httpx.Client``(시간 제한은 :class:`~swing_it.news.judge.BatchJudge` 가 요청마다 준다).
    """
    return httpx.Client()


def _batch_judge(client: httpx.Client, state: Path) -> BatchJudge:
    """``news.judge`` 의 배치 기계를 이 상태 파일로 쓰는 :class:`~swing_it.news.judge.BatchJudge`.

    쓰는 것은 제출(:meth:`~BatchJudge.submit` — POST 한 번, 재시도 없음)·불확실 생성 확인·채택·폴링·조회뿐이다.
    :meth:`~BatchJudge.collect` 는 부르지 않는다(판정 원장·v2 캐시 형식이라 이 도구의 결과 파일과 다르다) —
    그래서 ``cache``·``errors`` 경로는 만들어지지 않는다. ``model`` 은 생성자 검사용이고, 요청 본문의 모델은 각 요청이 정한다
    (교사 요청은 :data:`TEACHER_MODEL`).

    Args:
        client: HTTP 클라이언트.
        state: 상태 파일 ``<이름>.state.json`` (옆에 ``<이름>.batches.log`` 가 생긴다).

    Returns:
        판정기 인스턴스.

    Raises:
        SystemExit: ``ANTHROPIC_API_KEY`` 가 없을 때(:func:`_key`).
    """
    return BatchJudge(
        client=client,
        api_key=_key(),
        model=MODEL,
        cache=state.with_suffix(".unused.jsonl"),
        errors=state.with_suffix(".unused-errors.jsonl"),
        state=state,
        budget_usd=float("inf"),
    )


def _collect_batches(bj: BatchJudge, on_result: Callable[[str, dict], None]) -> int:
    """상태에 기록됐지만 처리하지 않은 배치를 끝날 때까지 기다려 결과마다 ``on_result(쌍 키, result)`` 를 부른다.

    결과가 빠진 요청은 ``{"type": "missing_result"}`` 로 넘긴다. 한 배치의 결과를 다 넘긴 뒤에만 처리 완료로 표시한다 —
    중간에 죽으면 다시 돌릴 때 그 배치를 다시 수집한다(같은 키의 행이 한 번 더 붙고, 읽을 때는 마지막 행을 쓴다).

    Args:
        bj: :func:`_batch_judge` 결과.
        on_result: 결과 콜백.

    Returns:
        넘긴 결과 수.

    Raises:
        httpx.HTTPStatusError: 배치 조회·결과 다운로드 실패.
        ValueError: 결과가 있는데 이 청크의 요청이 하나도 없을 때(다른 배치를 채택했다).
    """
    n = 0
    for entry in [b for b in bj._load_state()["batches"] if not b.get("processed")]:
        batch = bj.wait(entry["id"])
        text = bj._http("GET", batch["results_url"]).text
        keys = entry["custom_ids"]
        seen: set[str] = set()
        for line in text.split("\n"):  # splitlines 는 JSON 문자열 안의 U+2028·U+0085 에서도 자른다
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row.get("custom_id")
            if cid not in keys or cid in seen:
                continue
            seen.add(cid)
            on_result(keys[cid], row.get("result") or {})
            n += 1
        if keys and not seen and text.strip():
            # 그대로 두면 청크가 끝난 것으로 표시되고, 다음 실행이 같은 요청을 다시 제출해 과금한다(judge.collect 와 같은 검사).
            raise ValueError(f"batch {entry['id']}: none of its results belong to this chunk -- wrong batch adopted?")
        for cid in sorted(set(keys) - seen):
            on_result(keys[cid], {"type": "missing_result"})
            n += 1
        state = bj._load_state()
        for b in state["batches"]:
            if b["id"] == entry["id"]:
                b["processed"] = True
        bj._save_state(state)
    return n


def _submit_batches(bj: BatchJudge, requests: list[tuple[str, dict]]) -> None:
    """(쌍 키, Messages 본문) 목록을 :data:`~swing_it.news.judge.CHUNK` 개씩 배치로 만든다.

    청크 번호 = 상태에 기록된 배치 수(다시 돌려도 같은 번호) — 그 번호의 생성이 불확실했으면 먼저
    :meth:`~BatchJudge._resolve_uncertain` 이 확인하고, 만들어졌을지 모르면 ``SubmitUncertain`` 으로 멈춘다.

    Args:
        bj: :func:`_batch_judge` 결과.
        requests: (쌍 키, 요청 본문) 목록.

    Raises:
        swing_it.news.judge.SubmitUncertain: 생성 여부를 모를 때(재시도하지 않는다).
        httpx.HTTPStatusError: 생성이 4xx 로 거절됐을 때(아무것도 만들어지지 않았다 — 401·403 포함).
    """
    for i in range(0, len(requests), CHUNK):
        part = requests[i : i + CHUNK]
        chunk = len(bj._load_state()["batches"])
        bj._resolve_uncertain(chunk)
        reqs = [{"custom_id": custom_id_of(k), "params": params} for k, params in part]
        bj.submit(reqs, {custom_id_of(k): k for k, _ in part}, chunk)


def _batch_flow(
    state: Path,
    build: Callable[[], list[tuple[str, dict]]],
    on_result: Callable[[str, dict], None],
    adopt: str | None = None,
) -> None:
    """배치 한 바퀴 — (채택 →) 미처리 배치 수집 → 남은 요청 제출 → 수집.

    ``build`` 는 미처리 배치를 수집한 **뒤에** 부른다 — 이전 실행이 제출만 하고 죽었으면 그 결과가 먼저 기록돼
    같은 요청을 두 번 제출하지 않는다.

    Args:
        state: 상태 파일.
        build: 아직 필요한 (쌍 키, 요청 본문) 목록을 만드는 함수.
        on_result: 결과 콜백(:func:`_collect_batches`).
        adopt: ``--adopt-batch`` — 불확실 생성에 해당하는 기존 배치 id.
    """
    with _client() as client:
        bj = _batch_judge(client, state)
        with bj.exclusive():
            if adopt:
                bj.adopt_batch(adopt)
            _collect_batches(bj, on_result)
            todo = build()
            if not todo:
                return
            print(f"batch: {len(todo)} requests -> {state}")
            _submit_batches(bj, todo)
            _collect_batches(bj, on_result)


class _Stopped(Exception):
    """``--sync`` 에서 앞선 호출이 실패해 이 호출을 건너뛰었다(:func:`_run_sync` 내부 신호)."""


def _run_sync(fn: Callable[[Any], dict], items: Iterable[Any], workers: int, write: Callable[[dict], None]) -> None:
    """``--sync`` 경로 — 스레드 풀로 ``fn`` 을 부르고 결과 행을 순서대로 ``write`` 한다.

    한 건이 예외(예: 401)를 내면 그 뒤에 시작하는 호출은 API 를 부르지 않고(``ex.map`` 은 항목을 미리 다 제출하므로
    작업자 안에서 막는다) 남은 작업을 취소한 뒤 그 첫 예외를 올린다 — 실패한 건부터 뒤로는 행을 쓰지 않는다.
    이미 진행 중이던 호출(최대 ``workers - 1`` 건)만 끝까지 간다.

    Args:
        fn: 항목 하나 → 결과 행.
        items: 항목들.
        workers: 동시 호출 수.
        write: 결과 행을 기록하는 함수.

    Raises:
        Exception: ``fn`` 이 처음 낸 예외 그대로.
    """
    print(SYNC_WARNING, file=sys.stderr)
    failed: list[Exception] = []

    def guarded(item: Any) -> dict:
        """앞선 호출이 실패했으면 부르지 않고, 실패하면 기록한다.

        Args:
            item: ``fn`` 의 인자.

        Returns:
            ``fn(item)``.

        Raises:
            _Stopped: 앞선 호출이 이미 실패했을 때.
        """
        if failed:
            raise _Stopped
        try:
            return fn(item)
        except Exception as exc:
            failed.append(exc)
            raise

    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        for row in ex.map(guarded, items):
            write(row)
    except _Stopped:
        raise failed[0] from None
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def cmd_sample(args: argparse.Namespace) -> None:
    """``sample`` — 400쌍 표본(main 260 + 나머지 140)을 뽑아 train/val/test 로 나눠 :data:`SAMPLE` 에 쓴다.

    Args:
        args: ``seed``·``pairs``·``cache45`` 를 가진 파싱된 인자.

    Raises:
        SystemExit: ``--cache45`` 가 없을 때.
    """
    # 표본은 4.5 판정의 subject 로 층화했다(main 260 + 나머지 140) — 같은 표본을 다시 뽑으려면 그 캐시가 있어야 한다.
    if not args.cache45:
        sys.exit(f"sample 은 Haiku 4.5 판정 캐시로 층화한다 — {CACHE45_ARCHIVE} 에서 universe_v2.jsonl 을 풀어 "
                 "--cache45 로 넘겨라(표본은 이미 뽑혀 있어 보통 다시 돌릴 일이 없다)")
    v45 = {}
    for line in Path(args.cache45).open(encoding="utf-8"):
        r = json.loads(line)
        v45[r["key"]] = r["v2"]
    pairs = [json.loads(line) for line in Path(args.pairs).open(encoding="utf-8")]
    pairs = [p for p in pairs if p["key"] in v45 and "2026-03" <= p["day"][:7] <= "2026-09"]
    rng = random.Random(args.seed)
    main = [p for p in pairs if v45[p["key"]]["subject"] == "main"]
    rest = [p for p in pairs if v45[p["key"]]["subject"] != "main"]
    pick = rng.sample(main, 260) + rng.sample(rest, 140)
    rng.shuffle(pick)
    D.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w") as fh:
        for i, p in enumerate(pick):
            split = "train" if i % 2 == 0 else ("val" if (i // 2) % 2 == 0 else "test")
            fh.write(
                json.dumps({**p, "split": split, "v45": v45[p["key"]]}, ensure_ascii=False) + "\n"
            )
    print(f"sample {len(pick)} -> {SAMPLE} (pairs in window {len(pairs)}, main {len(main)})")


def teacher_request(p: dict) -> dict:
    """교사(Opus 5.5) 요청 본문 — 운영 system + 채점표 + rationale 요구, system 은 ``cache_control`` 블록.

    Args:
        p: 표본 행(쌍 JSONL 형식).

    Returns:
        Messages API 요청 본문(배치 ``params`` 로도 그대로 쓴다).
    """
    _, user = build_prompt(
        code=p["code"],
        name=p["name"],
        market=p.get("market"),
        sector=p.get("sector"),
        title=p["title"],
        body=p.get("body") or "",
        category=p.get("category"),
    )
    system = (
        _SYSTEM
        + "\n\n"
        + RUBRIC
        + '\n\n스키마 필드에 더해 "rationale"(한두 문장, 한국어)을 넣어라.'
    )
    return {
        "model": TEACHER_MODEL,
        "max_tokens": 8000,
        "system": _cached_system(system),
        "output_config": {"effort": "medium"},
        "messages": [{"role": "user", "content": user}],
    }


def _teacher_row(key: str, resp: dict) -> dict:
    """교사 응답(동기 응답 JSON 또는 배치 결과의 ``message``) → 기록 행.

    Args:
        key: 쌍 키.
        resp: Messages 응답(``content``·``usage``·``stop_reason``).

    Returns:
        ``{"key", "usage", "stop"}`` 에 성공이면 ``"teacher"``(필드 + rationale), 파싱 실패면 ``"error"``.
    """
    txt = _text(resp)
    out = {"key": key, "usage": resp.get("usage", {}), "stop": resp.get("stop_reason")}
    try:
        start, end = txt.index("{"), txt.rindex("}") + 1
        raw = json.loads(txt[start:end])
        rationale = raw.pop("rationale", "")
        out["teacher"] = {**parse_features(raw).__dict__, "rationale": rationale}
    except (ValueError, SchemaError, KeyError) as exc:
        out["error"] = f"{type(exc).__name__}: {txt[:200]}"
    return out


def _teacher_one(p: dict) -> dict:
    """교사 라벨 한 건, 동기 호출(``--sync``).

    Args:
        p: 표본 행.

    Returns:
        :func:`_teacher_row` 행.

    Raises:
        httpx.HTTPError: :func:`_post` 가 멈췄을 때(행을 만들지 않는다).
    """
    return _teacher_row(p["key"], _post(teacher_request(p)))


def _teacher_result_row(key: str, result: dict) -> dict:
    """교사 배치 결과 한 건 → 기록 행. ``succeeded`` 가 아니면 ``api:`` 사유의 ``error`` 행.

    Args:
        key: 쌍 키.
        result: 배치 결과 행의 ``result``.

    Returns:
        기록 행.
    """
    if result.get("type") != "succeeded":
        return {"key": key, "usage": {}, "stop": None, "error": _api_error(result)}
    return _teacher_row(key, result.get("message") or {})


def cmd_teacher(args: argparse.Namespace) -> None:
    """``teacher`` — 아직 라벨이 없는 표본 행에 교사 라벨을 매겨 :data:`TEACHER` 에 덧붙인다(재개 가능).

    ``teacher`` 필드가 있는 행만 완료로 친다 — ``error`` 행(파싱·API 실패)은 다시 돌리면 재시도한다. 교사는 채점 대상이
    아니라 정답지라서 재시도가 후보 점수를 부풀리지 않고, 실패한 쌍이 채점 표본에서 조용히 빠지는 것을 막는다.

    Args:
        args: ``sync``·``workers``·``adopt_batch`` 를 가진 파싱된 인자.
    """
    sample = [json.loads(line) for line in SAMPLE.open()]
    done = {r["key"] for r in _rows(TEACHER) if "teacher" in r}
    usage: Counter[str] = Counter()
    TEACHER.parent.mkdir(parents=True, exist_ok=True)
    with TEACHER.open("a") as fh:

        def write(row: dict) -> None:
            """행을 덧붙이고 완료·usage 를 갱신한다.

            Args:
                row: 기록 행.
            """
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            usage["rows"] += 1
            if "teacher" in row:
                done.add(row["key"])
            for k in USAGE_FIELDS:
                usage[k] += int((row.get("usage") or {}).get(k, 0) or 0)

        def todo() -> list[dict]:
            """아직 교사 라벨이 없는 표본 행.

            Returns:
                표본 행 목록.
            """
            return [p for p in sample if p["key"] not in done]

        if args.sync:
            _run_sync(_teacher_one, todo(), args.workers, write)
        else:
            _batch_flow(
                LABELSET / "teacher.state.json",
                lambda: [(p["key"], teacher_request(p)) for p in todo()],
                lambda k, res: write(_teacher_result_row(k, res)),
                args.adopt_batch,
            )
    # 대략: Opus $4/$20 per M, 캐시 쓰기 1.25×·읽기 0.1×, 배치 50% 할인
    usd = (
        usage["input_tokens"] * 4
        + usage["cache_creation_input_tokens"] * 4 * 1.25
        + usage["cache_read_input_tokens"] * 4 * 0.1
        + usage["output_tokens"] * 20
    ) / 1e6 * (1.0 if args.sync else BATCH_DISCOUNT)
    print(f"teacher rows {usage.pop('rows', 0)} · tokens {dict(usage)} · ~${usd:.2f}")


# --- Haiku 5.5 prompt variants -----------------------------------------------------------

V3_EXTRA = """

필드 정의 보충(엄격히 따른다):
- persistence: one_off = 단발 사건·시황·루머·단기 테마·실적 무관 소식·소규모 단건 계약.
  multi_quarter = 다년 공급계약·수주잔고·신제품/신약 판매·증설 가동·가격 인상처럼 여러 분기 매출에 반영.
  structural = 신시장 진입·사업 전환·대형 M&A·규제 체제 변화·핵심 기술 확보처럼 경쟁 지위가 장기적으로 바뀜.
- sentiment_direction 은 주가가 아니라 회사 *사업*에 대한 방향이다. 호재 사실(수주·증설·허가)이면 1.
- freshness: 사실을 처음 전하면 new. 해설·칼럼·여러 기사 재가공이면 repeat."""


# --- LLM 없는 기준선: 키워드 규칙 -----------------------------------------------------------
# LLM 이 이 규칙보다 확실히 나아야 LLM 을 쓸 이유가 있다. 규칙은 채점표 정의를 그대로 키워드로 옮겼다(정답 보고 고치지 않는다).
import re as _re  # noqa: E402 — 원문 배치 그대로

_PRICE = _re.compile(
    r"상한가|하한가|급등|급락|신고가|신저가|주가\s*[+-]?\d|강세|약세|순매수|순매도|시황|마감|출렁"
)
_STRUCT = _re.compile(
    r"인수|합병|M&A|지분\s*인수|경영권|신사업|진출|전환|플랫폼|독점|규제\s*완화|법\s*개정|핵심\s*기술|원천\s*기술"
)
_MULTIQ = _re.compile(
    r"공급\s*계약|수주|계약\s*체결|증설|양산|가동|출시|판매\s*개시|허가|승인|가격\s*인상|장기\s*계약|수주잔고|실적\s*개선"
)
_POS = _re.compile(r"수주|계약|증설|양산|출시|허가|승인|개선|최대|흑자|성장|확대|인수|진출|수혜")
_NEG = _re.compile(r"적자|감소|하락|취소|해지|소송|제재|리콜|부진|악화|중단|철회")


def rules_label(p: dict) -> LabelFields:
    """LLM 없는 키워드 규칙 기준선 라벨.

    Args:
        p: 표본 행(``title``·``body``·``name``).

    Returns:
        :data:`FIELDS` 다섯 필드의 dict.
    """
    t = f"{p['title']} {p.get('body') or ''}"
    title = p["title"]
    name = p.get("name") or ""
    subject = (
        "main"
        if name and name in title[: max(12, len(name) + 6)]
        else ("partial" if name in title else "mention")
    )
    price = bool(_PRICE.search(title))
    pers = (
        "structural" if _STRUCT.search(t) else ("multi_quarter" if _MULTIQ.search(t) else "one_off")
    )
    pos, neg = bool(_POS.search(t)), bool(_NEG.search(t))
    sent = 0 if price or pos == neg else (1 if pos else -1)
    fresh = "repeat" if _re.search(r"칼럼|사설|기고|인터뷰|전망|분석|해설", title) else "new"
    return {
        "subject": subject,
        "persistence": pers,
        "sentiment_direction": sent,
        "freshness": fresh,
        "reports_price_move": price,
    }


PROMPTS = (
    D / "prompts"
)  # vN.txt = 운영 _SYSTEM 뒤에 붙는 보충(정의·예시). v2 = 보충 없음(운영 그대로)


def variant_addendum(variant: str) -> str | None:
    """프롬프트 변형 → 운영 system 뒤에 붙일 보충(:func:`~swing_it.news.prompt.system_with_addendum` 결합).

    ``v3`` 은 ``V3_EXTRA`` 가 ``"\\n\\n"`` 으로 시작하므로 strip 한 보충을 ``"\\n\\n"`` 으로 붙이면 예전
    ``system + V3_EXTRA`` 와 같은 문자열이다. 파일 변형도 예전과 같다(``"\\n\\n" + <file>.strip()``).

    Args:
        variant: ``v2`` (운영 그대로), ``v3`` (:data:`V3_EXTRA`), 그 밖은 :data:`PROMPTS` 의 ``<variant>.txt``.

    Returns:
        보충 문자열. ``v2`` 면 ``None``.

    Raises:
        OSError: 보충 파일이 없을 때.
    """
    if variant == "v2":
        return None
    if variant == "v3":
        return V3_EXTRA.strip()
    return (PROMPTS / f"{variant}.txt").read_text(encoding="utf-8").strip()


def haiku_request(p: dict, variant: str) -> MessagesRequest:
    """Haiku 5.5 프롬프트 변형의 요청 본문 — :func:`swing_it.news.judge.build_request` 의 ``params`` 그대로.

    모델 ``claude-haiku-5-5``, ``max_tokens`` 400, ``thinking`` 끔, ``temperature`` 없음, system 은 ``cache_control``
    블록 — 판정기와 같은 규칙으로 만든다(모델이 읽는 텍스트는 예전 평문 system 과 같다).

    Args:
        p: 표본 행(``key`` 포함).
        variant: :func:`variant_addendum` 참조.

    Returns:
        Messages API 요청 본문(배치 ``params`` 로도 그대로 쓴다).

    Raises:
        OSError: 보충 파일이 없을 때.
    """
    return build_request(p, MODEL, variant_addendum(variant))["params"]


def _haiku_row(key: str, txt: str) -> dict:
    """Haiku 응답 텍스트 → 기록 행 ``{"key", "v"}``. 스키마 위반이면 ``v`` None 에 ``schema:`` 사유.

    Args:
        key: 쌍 키.
        txt: 응답 text 블록을 이은 것.

    Returns:
        기록 행.
    """
    try:
        return {"key": key, "v": parse_features(txt).__dict__}
    except (SchemaError, ValueError) as exc:
        return {"key": key, "v": None, "error": f"schema: {type(exc).__name__}: {txt[:200]}"}


def _haiku_one(arg: tuple[dict, str]) -> dict:
    """Haiku 5.5 판정 한 건, 동기 호출(``--sync``, 스레드 풀 ``map`` 용).

    Args:
        arg: (표본 행, 변형 이름).

    Returns:
        :func:`_haiku_row` 행.

    Raises:
        httpx.HTTPError: :func:`_post` 가 멈췄을 때(행을 만들지 않는다).
    """
    p, variant = arg
    return _haiku_row(p["key"], _text(_post(haiku_request(p, variant))))


def _haiku_result_row(key: str, result: dict) -> dict:
    """Haiku 배치 결과 한 건 → 기록 행. ``succeeded`` 가 아니면 ``v`` None 에 ``api:`` 사유(재시도 대상).

    Args:
        key: 쌍 키.
        result: 배치 결과 행의 ``result``.

    Returns:
        기록 행.
    """
    if result.get("type") != "succeeded":
        return {"key": key, "v": None, "error": _api_error(result)}
    return _haiku_row(key, _text(result.get("message") or {}))


def fail_reason(row: dict | None) -> str:
    """실패 행의 사유 부류 — ``missing``(행 없음)·``schema``·``api``·``unknown``(사유 없는 옛 행).

    Args:
        row: 결과 파일의 마지막 행 또는 None.

    Returns:
        사유 부류.
    """
    if row is None:
        return "missing"
    err = row.get("error")
    if err is None:
        return "unknown"
    return "schema" if str(err).startswith("schema") else "api"


def needs_call(row: dict | None, retry_unknown: bool = False) -> bool:
    """이 키를 (다시) 물어야 하는지 — 재개 규칙.

    - 행 없음 → 묻는다.
    - 판정 있음 → 묻지 않는다.
    - ``schema`` 실패 → 묻지 않는다. 모델이 답했고 그 답이 틀린 형식이었다 — 다시 물으면 성공할 때까지 고르는 best-of-n
      이라 파싱률·정확도가 부풀려진다. 무조건부 정확도에서 오답으로 센다.
    - ``api`` 실패(배치 결과 ``errored``·``expired``·``canceled``·``missing_result``) → 다시 묻는다. 모델이 답하지
      않았으므로 다시 물어도 고르기가 아니다.
    - 사유 없는 옛 None 행(#25 이전) → ``retry_unknown`` 일 때만. 비재시도 4xx 였을 수도 스키마 실패였을 수도 있다.
      기본은 기록된 숫자(사전등록 수정 1 의 표, test split 은 한 번만)를 그대로 재현하도록 다시 묻지 않는다.

    Args:
        row: 결과 파일의 그 키 마지막 행 또는 None.
        retry_unknown: 사유 없는 옛 None 행도 다시 묻는다.

    Returns:
        물어야 하면 True.
    """
    if row is None:
        return True
    if row.get("v") is not None:
        return False
    reason = fail_reason(row)
    return reason == "api" or (reason == "unknown" and retry_unknown)


def _refuse_other_prompt(rows: dict[str, dict], state: Path, hashes: dict[str, str], out_path: Path) -> None:
    """이미 있는 답(수집 전 배치 포함)이 지금 프롬프트의 답인지 본다. 아니면 옛 프롬프트의 점수가 새 프롬프트 것으로 적힌다.

    Args:
        rows: 쌍 키 → 결과 파일의 마지막 행.
        state: 배치 상태 파일.
        hashes: 쌍 키 → 지금 보낼 입력의 해시.
        out_path: 결과 파일(메시지용).

    Raises:
        SystemExit: 다른 입력에 대한 답이 하나라도 있을 때.
    """
    old = {k: r["input_hash"] for k, r in rows.items() if r.get("input_hash")}
    if state.exists():
        for b in json.loads(state.read_text(encoding="utf-8"))["batches"]:
            if not b.get("processed"):
                sent = b.get("input_hashes") or {}
                old.update({key: sent[cid] for cid, key in b["custom_ids"].items() if cid in sent})
    changed = [k for k, h in old.items() if k in hashes and hashes[k] != h]
    if changed:
        sys.exit(f"{out_path}: {len(changed)}건이 지금과 다른 프롬프트·입력에 대한 답이다 — 새 변형 이름이나 --rep 를 쓴다")
    no_hash = sum(k in hashes and not r.get("input_hash") for k, r in rows.items())
    if no_hash:
        print(f"  입력 해시가 없는 옛 행 {no_hash}건 — 지금 프롬프트의 답인지 확인할 수 없다")


def cmd_eval(args: argparse.Namespace) -> None:
    """``eval`` — 변형 하나를 한 split 에서 채점하고 요약을 :data:`RUNS` ``/summary.jsonl`` 에 덧붙인다.

    ``--variant rules`` 면 키워드 기준선, 그 밖은 Haiku 5.5 판정(``<variant>_<split>_r<rep>.jsonl`` 로 재개 —
    다시 물을 키는 :func:`needs_call`, 같은 키의 행이 여럿이면 마지막 행을 쓴다). 기본은 Message Batches,
    ``--sync`` 면 동기 호출(경고). 요약 행에는 실패 사유 부류별 수(``fail_reasons``)를 같이 적는다.

    Args:
        args: ``variant``·``split``·``rep``·``sync``·``workers``·``adopt_batch``·``retry_unknown``·``baseline45`` 를
            가진 파싱된 인자.
    """
    sample = {p["key"]: p for p in map(json.loads, SAMPLE.open())}
    teacher = {r["key"]: r["teacher"] for r in map(json.loads, TEACHER.open()) if "teacher" in r}
    keys = [k for k, p in sample.items() if p["split"] == args.split and k in teacher]
    if args.variant == "rules":
        summ = report(
            keys, teacher, {k: rules_label(sample[k]) for k in keys}, sample, f"rules {args.split}"
        )
        RUNS.mkdir(parents=True, exist_ok=True)
        with (RUNS / "summary.jsonl").open("a") as fh:
            fh.write(json.dumps({"variant": "rules", "split": args.split, "rep": 1, **summ}) + "\n")
        return
    out_path = RUNS / f"{args.variant}_{args.split}_r{args.rep}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = {r["key"]: r for r in _rows(out_path)}
    state_path = out_path.with_name(out_path.stem + ".state.json")
    hashes = {k: request_input_hash({"custom_id": k, "params": haiku_request(sample[k], args.variant)}) for k in keys}
    _refuse_other_prompt(rows, state_path, hashes, out_path)
    unknown = sum(fail_reason(rows[k]) == "unknown" for k in keys if k in rows and rows[k].get("v") is None)
    if unknown and not args.retry_unknown:
        print(f"  사유 없는 옛 실패 행 {unknown}건은 다시 묻지 않고 실패로 센다(--retry-unknown 이면 재시도)")

    def todo() -> list[str]:
        """아직 (다시) 물어야 하는 키(:func:`needs_call`).

        Returns:
            쌍 키 목록.
        """
        return [k for k in keys if needs_call(rows.get(k), args.retry_unknown)]

    with out_path.open("a") as fh:

        def write(row: dict) -> None:
            """행을 덧붙이고 마지막 행으로 기억한다.

            Args:
                row: 기록 행.
            """
            row = {**row, "input_hash": hashes.get(row["key"])}
            rows[row["key"]] = row
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

        if args.sync:
            _run_sync(_haiku_one, [(sample[k], args.variant) for k in todo()], args.workers, write)
        else:
            _batch_flow(
                state_path,
                lambda: [(k, haiku_request(sample[k], args.variant)) for k in todo()],
                lambda k, res: write(_haiku_result_row(k, res)),
                args.adopt_batch,
            )
    have = {k: r.get("v") for k, r in rows.items()}
    reasons = Counter(fail_reason(rows.get(k)) for k in keys if not have.get(k))
    if reasons:
        print(f"  실패 사유: {dict(reasons)}")
    summ = report(keys, teacher, have, sample, f"haiku55 {args.variant} {args.split} r{args.rep}",
                  baseline45=args.baseline45)
    with (RUNS / "summary.jsonl").open("a") as fh:
        fh.write(
            json.dumps({"variant": args.variant, "split": args.split, "rep": args.rep, **summ,
                        "fail_reasons": dict(reasons)})
            + "\n"
        )


def is_event(v: dict) -> bool:
    """스윙 사건 정의(사전등록) — main · 호재 · 비반복 · 주가보도 아님.

    Args:
        v: 판정 필드 dict.

    Returns:
        스윙 사건이면 True.
    """
    return (
        v["subject"] == "main"
        and v["sentiment_direction"] == 1
        and v["freshness"] != "repeat"
        and not v["reports_price_move"]
    )


def report(keys: list[str], teacher: dict[str, dict], cand: dict[str, dict | None], sample: dict[str, dict],
           name: str, baseline45: bool = False) -> dict:
    """채점 요약을 찍고 돌려준다. ``baseline45`` 면 표본 행에 박힌 Haiku 4.5 판정(``v45``)과의 비교 열도 찍는다 —
    기본 끔(2026-10-12 Haiku 5.5 단일화). 켜도 ``v45`` 가 없는 표본 행이 있으면 그 열은 건너뛴다. 반환값엔 넣지 않는다.

    Args:
        keys: 채점할 쌍 키(교사 라벨이 있는 것).
        teacher: 쌍 키 → 교사 라벨.
        cand: 쌍 키 → 후보 판정(파싱 실패는 None 또는 없음).
        sample: 쌍 키 → 표본 행.
        name: 출력 머리말.
        baseline45: Haiku 4.5 기준선 열을 찍는다.

    Returns:
        ``n``·``parsed``·``failed``·``event_f1``·``pers_acc``·``pers_macro_main``·``acc_<필드>``·``acc_all_<필드>`` 요약.
        ``acc_<필드>`` 와 사건·지속성 지표는 파싱 성공 쌍만 분모로 하는 조건부 지표다(예전 그대로).
        ``acc_all_<필드>`` 는 무조건부 — 분모가 ``n`` 전체이고 실패(None·없음)를 오답으로 센다. 실패율이 다른 변형끼리는
        이 열로 비교한다(조건부 열은 실패가 많은 쪽이 유리할 수 있다).
    """
    ok = [k for k in keys if cand.get(k)]
    b45 = baseline45 and all(sample[k].get("v45") for k in ok)
    print(f"\n== {name} · n={len(keys)} parsed={len(ok)} failed={len(keys) - len(ok)}")
    if baseline45 and not b45:
        print("  (haiku45 기준선 건너뜀 — 표본 행에 v45 가 없다)")
    acc = {}
    acc_all = {}
    for f in FIELDS:
        hits = sum(cand[k][f] == teacher[k][f] for k in ok)
        acc[f] = hits / max(1, len(ok))
        acc_all[f] = hits / max(1, len(keys))
        line = f"  {f:20s} {acc[f]:6.1%}   (all {acc_all[f]:6.1%})"
        if b45:
            b = sum(sample[k]["v45"][f] == teacher[k][f] for k in ok) / max(1, len(ok))
            line += f"   (haiku45 {b:6.1%})"
        print(line)
    te = {k for k in ok if is_event(teacher[k])}
    ce = {k for k in ok if is_event(cand[k])}
    tp = len(te & ce)
    prec, rec = tp / max(1, len(ce)), tp / max(1, len(te))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    pers = sum(cand[k]["persistence"] == teacher[k]["persistence"] for k in te) / max(1, len(te))
    tm = [k for k in ok if teacher[k]["subject"] == "main"]

    def macro(get: Callable[[str], str]) -> tuple[float, list[float]]:
        """교사 main 행에서 persistence 세 부류의 macro-F1.

        Args:
            get: 쌍 키 → 예측 persistence.

        Returns:
            (macro-F1, 부류별 F1 [one_off, multi_quarter, structural]).
        """
        f1s = []
        for c in ("one_off", "multi_quarter", "structural"):
            tp_ = sum(get(k) == c and teacher[k]["persistence"] == c for k in tm)
            pp = sum(get(k) == c for k in tm)
            gt = sum(teacher[k]["persistence"] == c for k in tm)
            pr_, rc_ = tp_ / max(1, pp), tp_ / max(1, gt)
            f1s.append(0.0 if tp_ == 0 else 2 * pr_ * rc_ / (pr_ + rc_))
        return sum(f1s) / 3, f1s

    pm, pm_c = macro(lambda k: cand[k]["persistence"])
    s_pm = s_f1 = s_pers = ""
    if b45:
        h45e = {k for k in ok if is_event(sample[k]["v45"])}
        f1_45 = 2 * len(te & h45e) / max(1, len(te) + len(h45e))
        pers45 = sum(sample[k]["v45"]["persistence"] == teacher[k]["persistence"] for k in te) / max(1, len(te))
        pm45, _ = macro(lambda k: sample[k]["v45"]["persistence"])
        s_pm, s_f1, s_pers = f"   haiku45 {pm45:.3f}", f"   haiku45 F1 {f1_45:.3f}", f"   haiku45 {pers45:.1%}"
    print(f"  PERSIST macro-F1 | teacher main (n={len(tm)}): {pm:.3f} {[round(x, 2) for x in pm_c]}{s_pm}")
    print(f"  EVENT  F1 {f1:.3f} (P {prec:.2f} R {rec:.2f}, teacher {len(te)} · cand {len(ce)}){s_f1}")
    print(f"  PERSISTENCE | teacher events: {pers:.1%}{s_pers}")
    print(
        "  teacher events persistence:",
        Counter(teacher[k]["persistence"] for k in te),
        "| cand:",
        Counter(cand[k]["persistence"] for k in te),
    )
    return {
        "n": len(keys),
        "parsed": len(ok),
        "event_f1": round(f1, 4),
        "pers_acc": round(pers, 4),
        "pers_macro_main": round(pm, 4),
        **{f"acc_{f}": round(v, 4) for f, v in acc.items()},
        "failed": len(keys) - len(ok),
        **{f"acc_all_{f}": round(v, 4) for f, v in acc_all.items()},
    }


def _add_call_args(p: argparse.ArgumentParser) -> None:
    """``teacher``·``eval`` 공통 호출 인자 — ``--sync``·``--workers``·``--adopt-batch``.

    Args:
        p: 하위 명령 파서.
    """
    p.add_argument("--sync", action="store_true",
                   help="동기 /v1/messages 로 부른다(경고 — 레포 규칙은 Batch API 의무, 기본은 배치)")
    p.add_argument("--workers", type=int, default=8, help="--sync 동시 호출 수")
    p.add_argument("--adopt-batch", default=None, metavar="ID",
                   help="생성이 불확실했던(SubmitUncertain) 청크의 실제 배치 id 를 기록하고 수집한다")


def main(argv: list[str] | None = None) -> None:
    """CLI — ``sample`` · ``teacher`` · ``eval`` 하위 명령으로 보낸다.

    Args:
        argv: 인자 목록(시험용). ``None`` 이면 ``sys.argv``.
    """
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--pairs", default=str(PAIRS), help="2026-03~09 쌍(daytrade-it 운영 사전필터)")
    s.add_argument("--cache45", default=None,
                   help=f"그 쌍의 Haiku 4.5 판정 캐시(universe_v2.jsonl) — 필수, {CACHE45_ARCHIVE.name} 에 보관")
    t = sub.add_parser("teacher")
    _add_call_args(t)
    e = sub.add_parser("eval")
    e.add_argument("--variant", default="v2")
    e.add_argument("--rep", type=int, default=1)
    e.add_argument("--split", default="train", choices=("train", "val", "test"))
    _add_call_args(e)
    e.add_argument("--retry-unknown", action="store_true",
                   help="사유 없는 옛(#25 이전) None 행도 다시 묻는다(기본: 실패로 세고 다시 묻지 않는다)")
    e.add_argument("--baseline45", action="store_true",
                   help="표본 행에 박힌 Haiku 4.5 판정(v45)과의 비교 열도 찍는다(기본 끔)")
    args = ap.parse_args(argv)
    {"sample": cmd_sample, "teacher": cmd_teacher, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
