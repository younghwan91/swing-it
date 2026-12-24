"""배치 판정기 — Batch API 를 httpx.MockTransport 로만 친다(네트워크 절대 안 씀).

daytrade-it ``tests/unit/scripts/test_judge_batch.py`` 의 안전 동작 테스트를 그대로 옮기고(예산·재개·재시도 금지·
오류 파일·입력 해시), 이식하며 더한 것 — system 프롬프트 캐싱, 실측 usage 기록, 캐시 인지 비용 추정 — 을 덧붙였다.
"""

import datetime as dt
import json
from pathlib import Path

import httpx
import pytest

import swing_it.news.judge as judge_batch
from swing_it.news.judge import (
    BatchJudge,
    BudgetExceeded,
    SubmitUncertain,
    build_request,
    cache_row_valid,
    custom_id_of,
    estimate_cost,
    pair_input_hash,
    request_input_hash,
    retry_after_seconds,
    stratified_sample,
    usage_cost,
)
from swing_it.news.prefilter import PairFilter
from swing_it.news.prompt import (
    _MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    ArticleFeatures,
    build_prompt,
    judgment_input_hash,
)

FEATS = {
    "subject": "main",
    "reports_price_move": False,
    "material_type": "수주",
    "persistence": "multi_quarter",
    "specificity": 3,
    "freshness": "new",
    "surprise": 1,
    "sentiment_direction": 1,
    "sentiment_strength": 2,
    "scale_vs_size": "medium",
}
UUID = "595eead7-3889-57cd-bdc5-fc299f660c70"


def _pair(i: int, month: str = "2026-09", sector: str = "IT", session: str = "intraday") -> dict:
    return {
        "key": f"{UUID[:-4]}{i:04d}|{i:06d}",
        "code": f"{i:06d}",
        "name": f"회사{i}",
        "market": "KOSPI",
        "sector": sector,
        "title": f"제목 {i}",
        "body": "요약 " * 50,
        "category": None,
        "month": month,
        "session": session,
    }


def test_build_request_uses_live_prompt_and_limits() -> None:
    p = _pair(1)
    req = build_request(p, model="claude-haiku-5-5")
    system, user = build_prompt(
        code=p["code"],
        name=p["name"],
        market=p["market"],
        sector=p["sector"],
        title=p["title"],
        body=p["body"],
        category=p["category"],
    )
    assert req["custom_id"] == custom_id_of(p["key"])
    assert len(req["custom_id"]) <= 64 and "|" not in req["custom_id"]
    assert req["params"] == {
        "model": "claude-haiku-5-5",
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "disabled"},
        "max_tokens": _MAX_OUTPUT_TOKENS,
        "messages": [{"role": "user", "content": user}],
    }
    plain = build_request(p, model="claude-haiku-5-5", cache_system=False)
    assert plain["params"]["system"] == system


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-haiku-4-5-20251001", "m"])
def test_only_haiku55_builds_requests(tmp_path: Path, model: str) -> None:
    """2026-10-12 Haiku 5.5 단일화 — 다른 모델은 요청도, 판정기도 만들지 않는다(다른 모델 가격으로 추정하지도 않는다)."""
    with pytest.raises(ValueError):
        build_request(_pair(1), model=model)
    with pytest.raises(ValueError):
        usage_cost({"input_tokens": 1}, model)
    with pytest.raises(ValueError):
        BatchJudge(client=httpx.Client(), api_key=None, model=model, cache=tmp_path / "c.jsonl",
                   errors=tmp_path / "e.jsonl", state=tmp_path / "s.json", budget_usd=0.0)


def test_cli_rejects_haiku45_before_reading_anything(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="claude-haiku-5-5"):
        judge_batch.main(["--model", "claude-haiku-4-5-20251001", "--collect-only", "--run", "x",
                          "--state", str(tmp_path / "s.json")])


def test_stratified_sample_is_proportional_seeded_and_covers_strata() -> None:
    pairs = [_pair(i, month="2026-08" if i < 80 else "2026-09") for i in range(100)]
    a = stratified_sample(pairs, 10, ["month", "sector", "session"], seed=7)
    b = stratified_sample(list(reversed(pairs)), 10, ["month", "sector", "session"], seed=7)
    assert [p["key"] for p in a] == [p["key"] for p in b]
    months = [p["month"] for p in a]
    assert months.count("2026-08") == 8 and months.count("2026-09") == 2
    assert stratified_sample(pairs, 500, ["month"], seed=1) == sorted(pairs, key=lambda p: p["key"])


def test_estimate_cost_is_batch_discounted_haiku_price() -> None:
    reqs = [build_request(_pair(i), model="claude-haiku-5-5", cache_system=False) for i in range(10)]
    est = estimate_cost(reqs, chars_per_token=1.0, output_tokens=200)
    chars = sum(
        len(r["params"]["system"]) + len(r["params"]["messages"][0]["content"]) for r in reqs
    )
    assert est["input_tokens"] == chars and est["cached_system_tokens"] == 0 and est["is_estimate"]
    assert est["usd"] == pytest.approx((chars * 0.10 + 10 * 200 * 0.50) / 1e6 * 0.5)


def test_estimate_cost_prices_cached_system_as_one_write_then_reads() -> None:
    reqs = [build_request(_pair(i), model="claude-haiku-5-5") for i in range(10)]
    sys_chars = len(reqs[0]["params"]["system"][0]["text"])
    user = sum(len(r["params"]["messages"][0]["content"]) for r in reqs)
    est = estimate_cost(reqs, chars_per_token=1.0, output_tokens=100)
    assert est["cached_system_tokens"] == 10 * sys_chars
    billed_in = user + sys_chars * 1.25 + 9 * sys_chars * 0.1
    assert est["usd"] == pytest.approx((billed_in * 0.10 + 1000 * 0.50) / 1e6 * 0.5)
    # 적중률 0 이면 매번 쓰기(1.25×) — 캐싱 안 한 것보다 비싸다
    worst = estimate_cost(reqs, chars_per_token=1.0, output_tokens=100, cache_hit_rate=0.0)
    flat = estimate_cost([build_request(_pair(i), "claude-haiku-5-5", cache_system=False) for i in range(10)],
                         chars_per_token=1.0, output_tokens=100)
    assert worst["usd"] > flat["usd"] > est["usd"]


class FakeAPI:
    """Minimal Message Batches API: create -> in_progress once -> ended."""

    def __init__(self, result_for=None, prefix: str = "b") -> None:
        self.prefix = prefix
        self.created: list[dict] = []
        self.created_at: list[str] = []
        self.posts = 0
        self.polls = 0
        self.result_for = result_for or (lambda _cid: {"type": "succeeded", "message": _msg(FEATS)})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "k"
        assert request.headers["anthropic-version"] == "2023-06-01"
        path = request.url.path
        if request.method == "GET" and path == "/v1/messages/batches":
            data = [
                {
                    "id": f"{self.prefix}{i + 1}",
                    "created_at": self.created_at[i],
                    "request_counts": {"processing": len(b["requests"])},
                }
                for i, b in reversed(list(enumerate(self.created)))
            ]
            return httpx.Response(200, json={"data": data, "has_more": False})
        if request.method == "POST" and path == "/v1/messages/batches":
            self.posts += 1
            body = json.loads(request.content)
            self.created.append(body)
            self.created_at.append(dt.datetime.now(dt.UTC).isoformat())
            return httpx.Response(
                200,
                json={
                    "id": f"{self.prefix}{len(self.created)}",
                    "processing_status": "in_progress",
                },
            )
        if (
            request.method == "GET"
            and path.startswith("/v1/messages/batches/")
            and not path.endswith("/results")
        ):
            bid = path.rsplit("/", 1)[1]
            self.polls += 1
            status = "ended" if self.polls % 2 == 0 else "in_progress"
            return httpx.Response(
                200,
                json={
                    "id": bid,
                    "processing_status": status,
                    "request_counts": {
                        "processing": len(
                            self.created[int(bid[len(self.prefix) :]) - 1]["requests"]
                        )
                    },
                    "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"
                    if status == "ended"
                    else None,
                },
            )
        if path.endswith("/results"):
            bid = path.split("/")[-2]
            reqs = self.created[int(bid[len(self.prefix) :]) - 1]["requests"]
            lines = [
                json.dumps({"custom_id": r["custom_id"], "result": self.result_for(r["custom_id"])})
                for r in reqs
            ]
            return httpx.Response(200, text="\n".join(lines) + "\n")
        return httpx.Response(404)


def _msg(payload: dict | str) -> dict:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 1300, "output_tokens": 150},
    }


def _judge(tmp_path: Path, api: FakeAPI, budget: float = 100.0, chunk: int = 10_000) -> BatchJudge:
    client = httpx.Client(transport=httpx.MockTransport(api), base_url="https://api.anthropic.com")
    return BatchJudge(
        client=client,
        api_key="k",
        model="claude-haiku-5-5",
        cache=tmp_path / "cache.jsonl",
        errors=tmp_path / "errors.jsonl",
        state=tmp_path / "state.json",
        budget_usd=budget,
        chunk=chunk,
        sleep=lambda _s: None,
    )


def test_budget_abort_submits_nothing(tmp_path: Path) -> None:
    api = FakeAPI()
    j = _judge(tmp_path, api, budget=0.0001)
    with pytest.raises(BudgetExceeded):
        j.run([_pair(i) for i in range(5)], sample=5, stratify=["month"], seed=1)
    assert api.created == []
    assert not (tmp_path / "state.json").exists()


def test_run_submits_polls_and_writes_cache_skipping_cached(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(4)]
    (tmp_path / "cache.jsonl").write_text(
        json.dumps({"key": pairs[0]["key"], "v2": {"score": 0}}) + "\n"
    )
    api = FakeAPI()
    j = _judge(tmp_path, api)
    summary = j.run(pairs, sample=100, stratify=["month"], seed=1)
    assert len(api.created) == 1
    assert len(api.created[0]["requests"]) == 3
    rows = [json.loads(line) for line in (tmp_path / "cache.jsonl").open()]
    assert [r["key"] for r in rows[1:]] == sorted(p["key"] for p in pairs[1:])
    assert rows[1]["v2"]["score"] == pytest.approx(ArticleFeatures(**FEATS).score())
    assert set(rows[1]["v2"]) == set(FEATS) | {"score"}
    assert summary["succeeded"] == 3
    state = json.loads((tmp_path / "state.json").read_text())
    assert all(b["processed"] for b in state["batches"])


def test_results_errored_and_schema_failures_go_to_errors_file(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(3)]
    cids = [custom_id_of(p["key"]) for p in sorted(pairs, key=lambda p: p["key"])]

    def result_for(cid: str) -> dict:
        if cid == cids[0]:
            return {
                "type": "errored",
                "error": {"type": "error", "error": {"type": "overloaded_error", "message": "x"}},
            }
        if cid == cids[1]:
            return {"type": "succeeded", "message": _msg({**FEATS, "persistence": "forever"})}
        return {"type": "succeeded", "message": _msg(FEATS)}

    api = FakeAPI(result_for)
    summary = _judge(tmp_path, api).run(pairs, sample=10, stratify=["month"], seed=1)
    assert (summary["succeeded"], summary["failed"]) == (1, 2)
    errs = [json.loads(line) for line in (tmp_path / "errors.jsonl").open()]
    assert {e["reason"] for e in errs} == {"errored", "schema"}
    # MAX_ATTEMPTS=3 (live score_article tries 3 times): two more explicit runs
    # resubmit both, a fourth submits nothing
    for n in range(2):
        api_n = FakeAPI(result_for, prefix=f"r{n}b")
        _judge(tmp_path, api_n).run(pairs, sample=10, stratify=["month"], seed=1, new_run=True)
        assert len(api_n.created[0]["requests"]) == 2
    api4 = FakeAPI(result_for, prefix="r4b")
    _judge(tmp_path, api4).run(pairs, sample=10, stratify=["month"], seed=1, new_run=True)
    assert api4.created == []


def test_credit_and_auth_errors_do_not_burn_an_attempt(tmp_path: Path) -> None:
    """A per-request API error that is not the pair's fault was never a judgement.

    The batch run of 2026-09-16 came back with 61,515 rows of
    `invalid_request_error: "Your credit balance is too low"`. Counting those as
    attempts would lock those pairs out of MAX_ATTEMPTS for good, although not one
    of them was ever judged.
    """

    def errored(err_type: str) -> dict:
        return {"type": "error", "error": {"type": err_type, "message": "x"}}

    rows = [
        {
            "key": "a|1",
            "reason": "errored",
            "detail": errored("invalid_request_error"),
            "batch_id": "b1",
        },
        {
            "key": "a|1",
            "reason": "errored",
            "detail": errored("authentication_error"),
            "batch_id": "b2",
        },
        {
            "key": "b|1",
            "reason": "errored",
            "detail": errored("overloaded_error"),
            "batch_id": "b1",
        },
        {
            "key": "c|1",
            "reason": "schema",
            "detail": "persistence outside allowed set",
            "batch_id": "b1",
        },
        {"key": "d|1", "reason": "missing_result", "detail": None, "batch_id": "b1"},
    ]
    (tmp_path / "errors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = _judge(tmp_path, FakeAPI()).failure_counts()
    assert counts["a|1"] == 0  # credit / auth: never judged
    assert (counts["b|1"], counts["c|1"], counts["d|1"]) == (1, 1, 1)


def test_max_submit_caps_the_wave_and_leaves_the_run_resumable(tmp_path: Path) -> None:
    """The Batch API caps requests in flight (~100k), so a run submits in waves."""
    pairs = [_pair(i) for i in range(6)]
    api = FakeAPI()
    summary = _judge(tmp_path, api, chunk=2).run(
        pairs, sample=6, stratify=["month"], seed=1, max_submit=2
    )
    assert len(api.created) == 2  # 3 chunks planned, 2 submitted
    assert summary["submitted"] == 2 and summary["chunks_left"] == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["run"]["completed"] is False
    assert all(b["processed"] for b in state["batches"])  # the wave was collected

    summary = _judge(tmp_path, api, chunk=2).run(pairs, sample=6, stratify=["month"], seed=1)
    assert len(api.created) == 3 and summary["submitted"] == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["run"]["completed"] is True
    keys = {json.loads(line)["key"] for line in (tmp_path / "cache.jsonl").open()}
    assert keys == {p["key"] for p in pairs}


def test_failure_counts_dedupe_by_key_and_batch(tmp_path: Path) -> None:
    rows = [
        {"key": "a|1", "reason": "schema", "batch_id": "b1"},
        {"key": "a|1", "reason": "schema", "batch_id": "b1"},
        {"key": "a|1", "reason": "errored", "batch_id": "b2"},
    ]
    (tmp_path / "errors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _judge(tmp_path, FakeAPI()).failure_counts()["a|1"] == 2


class CrashOnSecondCreate(FakeAPI):
    def __init__(self) -> None:
        super().__init__()
        self.crash = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.crash and request.method == "POST" and len(self.created) == 1:
            raise httpx.ConnectError("boom")
        return super().__call__(request)


def test_crash_after_first_chunk_rerun_submits_only_the_rest_of_the_same_sample(
    tmp_path: Path,
) -> None:
    pairs = [_pair(i) for i in range(4)]
    api = CrashOnSecondCreate()
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api, chunk=2).run(pairs, sample=4, stratify=["month"], seed=1)
    assert len(api.created) == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["run"]["keys"] == sorted(p["key"] for p in pairs)
    log = [json.loads(line) for line in (tmp_path / "state.batches.log").open()]
    assert [r["id"] for r in log if "id" in r] == ["b1"]
    assert [r["chunk"] for r in log if r.get("uncertain")] == [1]
    first = {r["custom_id"] for r in api.created[0]["requests"]}

    api.crash = False
    # a different seed/sample on rerun must not matter: the stored sample wins
    summary = _judge(tmp_path, api, chunk=2).run(
        pairs + [_pair(9)], sample=1, stratify=["month"], seed=99
    )
    assert len(api.created) == 2
    second = {r["custom_id"] for r in api.created[1]["requests"]}
    assert first.isdisjoint(second) and len(second) == 2
    assert summary["succeeded"] == 4
    keys = {json.loads(line)["key"] for line in (tmp_path / "cache.jsonl").open()}
    assert keys == {p["key"] for p in pairs}


def test_completed_run_refuses_fresh_sample_without_new_run(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(4)]
    api = FakeAPI()
    _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    assert len(api.created) == 1
    summary = _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=2)
    assert len(api.created) == 1
    assert summary["refused"] is True
    _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=2, new_run=True)
    assert len(api.created) == 2
    assert len(api.created[1]["requests"]) == 2


def test_dry_run_makes_no_http_calls(tmp_path: Path) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise AssertionError("dry run must not call the API")

    client = httpx.Client(transport=httpx.MockTransport(boom))
    j = BatchJudge(
        client=client,
        api_key=None,
        model="claude-haiku-5-5",
        cache=tmp_path / "c.jsonl",
        errors=tmp_path / "e.jsonl",
        state=tmp_path / "s.json",
        budget_usd=0.0,
        sleep=lambda _s: None,
    )
    summary = j.run(
        [_pair(i) for i in range(20)],
        sample=5,
        stratify=["month", "sector", "session"],
        seed=3,
        dry_run=True,
    )
    assert summary["sample"] == 5
    assert summary["estimate"]["usd"] > 0


def test_resume_aborts_when_remaining_chunks_exceed_current_budget(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(4)]
    api = CrashOnSecondCreate()
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api, chunk=2).run(pairs, sample=4, stratify=["month"], seed=1)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["run"]["budget_usd"] == 100.0 and state["run"]["estimate"]["usd"] > 0
    api.crash = False
    logs: list[str] = []
    j = _judge(tmp_path, api, chunk=2, budget=0.0001)
    j.log = logs.append
    with pytest.raises(BudgetExceeded):
        j.run(pairs, sample=4, stratify=["month"], seed=1)
    assert len(api.created) == 1  # remaining chunk not submitted
    assert any("original estimate" in m for m in logs)
    assert any("remaining" in m for m in logs)


# --- F5: cache rows are keyed by the judged input ------------------------------


def test_cache_rows_store_the_input_hash_of_what_was_judged(tmp_path: Path) -> None:
    pairs = [_pair(1)]
    _judge(tmp_path, FakeAPI()).run(pairs, sample=10, stratify=["month"], seed=1)
    (row,) = [json.loads(line) for line in (tmp_path / "cache.jsonl").open()]
    req = build_request(pairs[0], "claude-haiku-5-5", cache_system=False)["params"]
    expected = judgment_input_hash(req["model"], req["system"], req["messages"][0]["content"])
    assert row["input_hash"] == expected == pair_input_hash(pairs[0], "claude-haiku-5-5")


def test_changed_input_is_rejudged(tmp_path: Path) -> None:
    pair = _pair(1)
    _judge(tmp_path, FakeAPI()).run([pair], sample=10, stratify=["month"], seed=1)
    api = FakeAPI()
    changed = {**pair, "title": "다른 제목"}
    _judge(tmp_path, api).run([changed], sample=10, stratify=["month"], seed=1, new_run=True)
    assert len(api.created) == 1 and len(api.created[0]["requests"]) == 1
    # the same input again: nothing to judge
    api2 = FakeAPI()
    _judge(tmp_path, api2).run([changed], sample=10, stratify=["month"], seed=1, new_run=True)
    assert api2.created == []


def test_legacy_rows_without_hash_valid_only_if_input_unchanged(tmp_path: Path) -> None:
    same = {**_pair(1), "summary": "요약 " * 50}  # body == summary: pre-F5 input unchanged
    fallback = {**_pair(2), "summary": "", "body": "제목 2"}  # pre-F5 body was ""
    (tmp_path / "cache.jsonl").write_text(
        "".join(json.dumps({"key": p["key"], "v2": {"score": 0}}) + "\n" for p in (same, fallback))
    )
    api = FakeAPI()
    _judge(tmp_path, api).run([same, fallback], sample=10, stratify=["month"], seed=1)
    assert [r["custom_id"] for r in api.created[0]["requests"]] == [custom_id_of(fallback["key"])]


# --- minor: batch create is never retried ---------------------------------------


class CreateFails(FakeAPI):
    """POST /batches answers `status`; with `phantom` the batch was created anyway."""

    def __init__(self, status: int, phantom: bool = False) -> None:
        super().__init__()
        self.status = status
        self.phantom = phantom
        self.failing = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.failing and request.method == "POST" and request.url.path == "/v1/messages/batches":
            if self.phantom:
                super().__call__(request)
            else:
                self.posts += 1
            return httpx.Response(self.status)
        return super().__call__(request)


def test_create_5xx_is_not_retried_and_fails_loudly(tmp_path: Path) -> None:
    api = CreateFails(500)
    with pytest.raises(SubmitUncertain, match="batches"):
        _judge(tmp_path, api).run(
            [_pair(i) for i in range(2)], sample=2, stratify=["month"], seed=1
        )
    assert api.posts == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["uncertain_submits"][0]["chunk"] == 0 and state["batches"] == []


def test_rerun_after_uncertain_create_refuses_when_an_unknown_batch_exists(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(2)]
    api = CreateFails(529, phantom=True)  # the batch exists server-side
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    api.failing = False
    with pytest.raises(SubmitUncertain, match="b1"):
        _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    assert api.posts == 1  # never resubmitted

    # adopting the batch records it for the chunk and collects it: no second create
    j = _judge(tmp_path, api)
    j.adopt_batch("b1")
    summary = j.run(pairs, sample=2, stratify=["month"], seed=1)
    assert api.posts == 1 and summary["succeeded"] == 2
    assert "uncertain_submits" not in json.loads((tmp_path / "state.json").read_text())


def test_rerun_after_uncertain_create_resubmits_when_no_batch_was_created(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(2)]
    api = CreateFails(503)
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    api.failing = False
    summary = _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    assert api.posts == 2 and summary["succeeded"] == 2


def test_adopt_refuses_a_batch_older_than_the_failed_create(tmp_path: Path) -> None:
    """요청 수만 같은 옛 배치를 채택하면 다른 작업의 결과를 이 청크 것으로 수집한다."""
    api = CreateFails(529, phantom=True)
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api).run([_pair(i) for i in range(2)], sample=2, stratify=["month"], seed=1)

    def old(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={**api(request).json(), "created_at": "2020-01-01T00:00:00Z"})

    with pytest.raises(ValueError, match="0 uncertain"):
        _judge(tmp_path, old).adopt_batch("b1")
    assert json.loads((tmp_path / "state.json").read_text())["batches"] == []


def test_collect_refuses_a_batch_with_none_of_our_ids(tmp_path: Path) -> None:
    """남의 배치면 멈춘다 — missing_result 로 적으면 쌍마다 시도 횟수가 하나씩 타고 청크가 끝난 것이 된다."""
    api = FakeAPI()

    def foreign(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results"):
            row = {"custom_id": "someone-else", "result": {"type": "succeeded", "message": _msg(FEATS)}}
            return httpx.Response(200, text=json.dumps(row) + "\n")
        return api(request)

    with pytest.raises(ValueError, match="wrong batch"):
        _judge(tmp_path, foreign).run([_pair(1)], sample=1, stratify=["month"], seed=1)
    assert not (tmp_path / "errors.jsonl").exists()
    assert [b["processed"] for b in json.loads((tmp_path / "state.json").read_text())["batches"]] == [False]


def test_polling_survives_a_transport_error_but_create_is_not_retried(tmp_path: Path) -> None:
    api, dropped = FakeAPI(), []

    def flaky(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and not dropped:
            dropped.append(request.url.path)
            raise httpx.ReadTimeout("slow", request=request)
        return api(request)

    summary = _judge(tmp_path, flaky).run([_pair(1)], sample=1, stratify=["month"], seed=1)
    assert dropped and summary["succeeded"] == 1 and api.posts == 1

    calls = []

    def down(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(httpx.ConnectError):
        _judge(tmp_path, down).wait("b1")
    assert len(calls) == judge_batch.JUDGE_HTTP.max_attempts


def test_collect_reads_results_with_unicode_line_separators(tmp_path: Path) -> None:
    """U+2028 은 JSON 문자열에 그대로 올 수 있다 — 거기서 줄을 자르면 돈을 낸 배치를 영영 못 모은다."""
    api = FakeAPI(lambda cid: {"type": "succeeded", "message": _msg(FEATS), "note": "가\u2028나\u0085다"})

    def raw(request: httpx.Request) -> httpx.Response:
        resp = api(request)
        if not request.url.path.endswith("/results"):
            return resp
        rows = [json.loads(line) for line in resp.text.split("\n") if line]
        return httpx.Response(200, content="\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode())

    summary = _judge(tmp_path, raw).run([_pair(i) for i in range(2)], sample=2, stratify=["month"], seed=1)
    assert summary["succeeded"] == 2


def test_append_jsonl_does_not_join_a_torn_line(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}', encoding="utf-8")
    judge_batch.append_jsonl(p, [{"b": 2}])
    assert [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()] == [{"a": 1}, {"b": 2}]


def test_create_4xx_raises_without_retry(tmp_path: Path) -> None:
    api = CreateFails(400)
    with pytest.raises(httpx.HTTPStatusError):
        _judge(tmp_path, api).run([_pair(1)], sample=1, stratify=["month"], seed=1)
    assert api.posts == 1
    assert "uncertain_submits" not in json.loads((tmp_path / "state.json").read_text())


def test_dry_run_calibrate_counts_tokens_but_never_creates_a_batch(tmp_path: Path) -> None:
    """--dry-run --calibrate N: only the free count_tokens endpoint, no batch create."""
    calls: list[str] = []

    def api(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/v1/messages/count_tokens":
            body = json.loads(request.content)
            system = body["system"]  # 캐싱 블록 그대로 count_tokens 에 간다
            assert system[0]["cache_control"] == {"type": "ephemeral"}
            chars = len(system[0]["text"]) + len(body["messages"][0]["content"])
            return httpx.Response(200, json={"input_tokens": round(chars / 1.32)})
        raise AssertionError(f"dry run must not call {request.url.path}")

    j = _judge(tmp_path, api, budget=0.0)
    summary = j.run(
        [_pair(i) for i in range(20)],
        sample=5,
        stratify=["month", "sector", "session"],
        seed=3,
        dry_run=True,
        calibrate=3,
    )
    assert calls == ["POST /v1/messages/count_tokens"] * 3
    assert j.chars_per_token == pytest.approx(1.32 / 1.1, rel=0.02)
    assert summary["over_budget"] is True
    assert not (tmp_path / "state.json").exists()


def test_cli_dry_run_passes_the_api_key_only_when_calibrating() -> None:
    from swing_it.news.judge import api_key_for

    assert api_key_for(dry_run=True, calibrate=0, lookup=lambda: "k") is None
    assert api_key_for(dry_run=True, calibrate=20, lookup=lambda: "k") == "k"
    assert api_key_for(dry_run=False, calibrate=0, lookup=lambda: "k") == "k"


# --- a 429 on create is a rejection, so it is retried (a 5xx never is) ---------


class RateLimitedCreates(FakeAPI):
    """Rejects the first `refusals` creates with 429: nothing queued, nothing billed."""

    def __init__(self, refusals: int = 2, retry_after: str | None = None) -> None:
        super().__init__()
        self.refusals = refusals
        self.retry_after = retry_after
        self.rejected = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if (
            request.method == "POST"
            and request.url.path == "/v1/messages/batches"
            and self.rejected < self.refusals
        ):
            self.rejected += 1
            headers = {"retry-after": self.retry_after} if self.retry_after else {}
            return httpx.Response(429, json={"type": "error"}, headers=headers)
        return super().__call__(request)


def test_create_retries_a_429_honouring_retry_after_without_double_creating(
    tmp_path: Path,
) -> None:
    pairs = [_pair(i) for i in range(4)]
    api = RateLimitedCreates(refusals=2, retry_after="30")
    j = _judge(tmp_path, api)
    waits: list[float] = []
    j.sleep = waits.append
    summary = j.run(pairs, sample=4, stratify=["month"], seed=1)
    assert api.rejected == 2
    assert len(api.created) == 1 and len(api.created[0]["requests"]) == 4
    assert waits[:2] == [30.0, 30.0]
    assert summary["succeeded"] == 4
    log = [json.loads(line) for line in (tmp_path / "state.batches.log").open()]
    assert len(log) == 1  # the rejected attempts are not billable and are not logged


def test_create_backs_off_then_gives_up_on_a_persistent_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_batch, "CREATE_429_RETRIES", 2)
    api = RateLimitedCreates(refusals=99)
    j = _judge(tmp_path, api)
    waits: list[float] = []
    j.sleep = waits.append
    with pytest.raises(httpx.HTTPStatusError):
        j.run([_pair(i) for i in range(2)], sample=2, stratify=["month"], seed=1)
    assert api.created == []
    assert waits == [judge_batch.CREATE_429_DELAY, judge_batch.CREATE_429_DELAY * 2]


def test_retry_after_seconds_falls_back_when_the_header_is_missing_or_junk() -> None:
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after": "12"}), 60.0) == 12.0
    assert retry_after_seconds(httpx.Response(429), 60.0) == 60.0
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after": "soon"}), 60.0) == 60.0


# --- --collect-only: bank what is already paid for, submit nothing -------------


def _stopped_run(tmp_path: Path) -> CrashOnSecondCreate:
    """A run whose first chunk got a batch and whose second chunk never did."""
    api = CrashOnSecondCreate()
    with pytest.raises(SubmitUncertain):
        _judge(tmp_path, api, chunk=2).run(
            [_pair(i) for i in range(4)], sample=4, stratify=["month"], seed=1
        )
    assert len(api.created) == 1
    api.crash = False
    return api


def test_collect_only_collects_pending_batches_and_submits_nothing(tmp_path: Path) -> None:
    api = _stopped_run(tmp_path)
    summary = _judge(tmp_path, api, chunk=2).run(
        [], sample=0, stratify=["month"], seed=1, collect_only=True
    )
    assert len(api.created) == 1  # the unsubmitted chunk stays unsubmitted
    assert summary["submitted"] == 0 and summary["succeeded"] == 2
    keys = {json.loads(line)["key"] for line in (tmp_path / "cache.jsonl").open()}
    submitted = {r["custom_id"] for r in api.created[0]["requests"]}
    assert {custom_id_of(k) for k in keys} == submitted
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["run"]["completed"] is False  # the rest can still be submitted later
    assert all(b["processed"] for b in state["batches"])


def test_collect_only_is_idempotent_and_reads_no_pairs(tmp_path: Path) -> None:
    api = _stopped_run(tmp_path)
    _judge(tmp_path, api, chunk=2).run([], sample=0, stratify=["month"], seed=1, collect_only=True)
    rows = len(list((tmp_path / "cache.jsonl").open()))
    summary = _judge(tmp_path, api, chunk=2).run(
        [], sample=0, stratify=["month"], seed=1, collect_only=True
    )
    assert summary["succeeded"] == 0  # nothing left unprocessed
    assert len(list((tmp_path / "cache.jsonl").open())) == rows


# --- A7: day filter ------------------------------------------------------


def _day_pairs() -> list[dict]:
    return [
        {"key": "a|000660", "day": "2026-03-17"},
        {"key": "b|005930", "day": "2026-03-18"},
        {"key": "c|005930", "day": "2026-03-19"},
        {"key": "d|005930", "day": "2026-04-01"},
    ]


def test_select_days_range_is_inclusive() -> None:
    kept = judge_batch.select_days(_day_pairs(), "2026-03-18..2026-03-19")
    assert [p["key"] for p in kept] == ["b|005930", "c|005930"]


def test_select_days_comma_list_keeps_file_order() -> None:
    kept = judge_batch.select_days(_day_pairs(), "2026-04-01,2026-03-17")
    assert [p["key"] for p in kept] == ["a|000660", "d|005930"]


def test_select_days_rejects_a_pairs_row_without_a_day() -> None:
    with pytest.raises(KeyError):
        judge_batch.select_days([{"key": "a|000660"}], "2026-03-17")


def test_select_days_can_select_nothing() -> None:
    assert judge_batch.select_days(_day_pairs(), "2026-05-01") == []


def test_cache_row_valid_rejects_an_empty_row() -> None:
    """`cache.get(key, {})` must not report an unjudged pair as judged.

    Without this guard the empty row misses `input_hash`, falls into the legacy
    branch, and hashes to the pair's own current input -- so every pair with no
    cache row at all looked cached.
    """
    pair = {
        "key": "k",
        "code": "005930",
        "name": "삼성전자",
        "market": "KOSPI",
        "sector": "반도체",
        "title": "제목",
        "body": "본문",
        "category": "",
    }
    assert cache_row_valid({}, pair, DEFAULT_MODEL) is False
    assert (
        cache_row_valid(
            {"input_hash": pair_input_hash(pair, DEFAULT_MODEL)},
            pair,
            DEFAULT_MODEL,
        )
        is True
    )


# --- 이식하며 더한 것: Haiku 5.5 요청 모양, system 캐싱, 실측 usage --------------------------


def test_haiku55_request_has_no_temperature_thinking_disabled_and_addendum() -> None:
    p = _pair(1)
    req = build_request(p, "claude-haiku-5-5", addendum="보충")["params"]
    system, user = build_prompt(code=p["code"], name=p["name"], market=p["market"], sector=p["sector"],
                                title=p["title"], body=p["body"], category=p["category"])
    assert "temperature" not in req
    assert req["thinking"] == {"type": "disabled"}
    assert req["system"] == [{"type": "text", "text": system + "\n\n보충", "cache_control": {"type": "ephemeral"}}]
    assert req["messages"] == [{"role": "user", "content": user}]


def test_input_hash_is_over_the_plain_system_so_old_cache_rows_stay_valid() -> None:
    """캐싱은 보내는 모양만 바꾼다 — 1단계 캐시 행(평문 system 으로 보낸 요청)의 해시와 같아야 한다."""
    p = _pair(1)
    cached = build_request(p, "claude-haiku-5-5", addendum="보충")
    plain = build_request(p, "claude-haiku-5-5", addendum="보충", cache_system=False)
    assert request_input_hash(cached) == request_input_hash(plain) == pair_input_hash(p, "claude-haiku-5-5", "보충")
    assert pair_input_hash(p, "claude-haiku-5-5", "보충") != pair_input_hash(p, "claude-haiku-5-5")
    row = {"key": p["key"], "input_hash": request_input_hash(plain)}
    assert cache_row_valid(row, p, "claude-haiku-5-5", "보충")
    assert not cache_row_valid(row, p, "claude-haiku-5-5")  # 보충이 다르면 다른 입력


USAGE = {"input_tokens": 1030, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1044,
         "output_tokens": 97}


def _msg_usage(payload: dict | str, usage: dict = USAGE) -> dict:
    return {**_msg(payload), "usage": usage}


def test_collect_records_billed_usage_per_result_in_state_and_summary(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(3)]
    cids = sorted(custom_id_of(p["key"]) for p in pairs)

    def result_for(cid: str) -> dict:
        if cid == cids[0]:  # 스키마 오류도 과금된다
            return {"type": "succeeded", "message": _msg_usage({**FEATS, "persistence": "forever"})}
        if cid == cids[1]:  # 첫 요청: 캐시 쓰기
            return {"type": "succeeded", "message": _msg_usage(FEATS, {**USAGE, "cache_creation_input_tokens": 1044,
                                                                          "cache_read_input_tokens": 0})}
        return {"type": "succeeded", "message": _msg_usage(FEATS)}

    api = FakeAPI(result_for)
    summary = _judge(tmp_path, api).run(pairs, sample=10, stratify=["month"], seed=1)
    assert (summary["succeeded"], summary["failed"]) == (2, 1)
    u = summary["usage"]
    assert u["input_tokens"] == 3 * 1030 and u["output_tokens"] == 3 * 97
    assert u["cache_creation_input_tokens"] == 1044 and u["cache_read_input_tokens"] == 2 * 1044
    assert u["results_with_usage"] == 3 and u["results_with_cache_read"] == 2
    assert summary["measured_usd"] == pytest.approx(usage_cost(u, "claude-haiku-5-5"))
    rows = [json.loads(line) for line in (tmp_path / "state.usage.jsonl").open()]
    assert len(rows) == 3 and {r["batch_id"] for r in rows} == {"b1"}
    assert set(rows[0]["usage"]) == set(judge_batch.USAGE_FIELDS)
    (batch,) = json.loads((tmp_path / "state.json").read_text())["batches"]
    assert batch["usage"]["cache_read_input_tokens"] == 2 * 1044
    assert batch["measured_usd"] == pytest.approx(summary["measured_usd"])


def test_usage_cost_uses_batch_prices_and_cache_multipliers() -> None:
    # claude-haiku-5-5 batch: $0.05/M input, $0.25/M output; cache read 0.1x, write 1.25x
    u = {"input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000,
         "cache_read_input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert usage_cost(u, "claude-haiku-5-5") == pytest.approx(0.05 + 0.05 * 1.25 + 0.05 * 0.1 + 0.25)


def test_resume_sends_the_stored_runs_addendum_not_todays_flag(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(4)]
    api = CrashOnSecondCreate()
    j = _judge(tmp_path, api, chunk=2)
    j.addendum = "r3"
    with pytest.raises(SubmitUncertain):
        j.run(pairs, sample=4, stratify=["month"], seed=1)
    api.crash = False
    j2 = _judge(tmp_path, api, chunk=2)  # 오늘의 CLI 는 보충 없음
    j2.run(pairs, sample=4, stratify=["month"], seed=1)
    second = api.created[1]["requests"][0]["params"]["system"][0]["text"]
    assert second.endswith("\n\nr3")
    assert json.loads((tmp_path / "state.json").read_text())["run"]["system_addendum"] == "r3"


def test_prefilter_is_off_by_default_and_a_parameter(tmp_path: Path) -> None:
    pairs = [{**_pair(i), "title": "[특징주] 급등", "related_n": 1} for i in range(2)] + [_pair(9)]
    s = _judge(tmp_path / "a", FakeAPI()).run(pairs, sample=10, stratify=["month"], seed=1, dry_run=True)
    assert (s["sample"], s["prefiltered"]) == (3, 0)
    j = _judge(tmp_path / "b", FakeAPI())
    j.prefilter = PairFilter()
    s = j.run(pairs, sample=10, stratify=["month"], seed=1, dry_run=True)
    assert (s["sample"], s["prefiltered"]) == (1, 2)


# --- 판정 원장(DB) 쓰기 -------------------------------------------------------------------


class FakeLedger:
    def __init__(self, fail: bool = False) -> None:
        from swing_it.news.judgments_db import V2_HAIKU55

        self.spec = V2_HAIKU55  # _judge 는 보충 없이 만든다
        self.fail = fail
        self.calls: list[list[dict]] = []

    def preflight(self, keys: list[str]) -> None:
        self.checked = keys

    def record(self, entries: list[dict]) -> dict:
        self.calls.append(entries)
        if self.fail:
            raise RuntimeError("db down")
        return {"inserted": len(entries), "updated": 0, "unchanged": 0}


class EndedAPI(FakeAPI):
    """종료된 배치에 ended_at 을 붙인다(실제 API 처럼)."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        resp = super().__call__(request)
        path = request.url.path
        if request.method == "GET" and path.startswith("/v1/messages/batches/") and not path.endswith("/results"):
            body = resp.json()
            if body["processing_status"] == "ended":
                body["ended_at"] = "2026-10-09T01:02:03Z"
                return httpx.Response(200, json=body)
        return resp


def test_collect_writes_the_ledger_with_exact_result_time_and_usage(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(4)]
    cids = sorted(custom_id_of(p["key"]) for p in pairs)

    def result_for(cid: str) -> dict:
        if cid == cids[0]:
            return {"type": "succeeded", "message": _msg_usage({**FEATS, "persistence": "forever"})}
        if cid == cids[1]:  # 크레딧 부족 — 판정 시도가 아니다
            return {"type": "errored", "error": {"type": "error", "error": {"type": "invalid_request_error"}}}
        return {"type": "succeeded", "message": _msg_usage(FEATS)}

    led = FakeLedger()
    j = _judge(tmp_path, EndedAPI(result_for))
    j.ledger = led
    j.run(pairs, sample=10, stratify=["month"], seed=1)
    (entries,) = led.calls
    assert len(entries) == 3  # 성공 2 + 스키마 오류 1, 크레딧 거절은 빠진다
    ok = [e for e in entries if e["output"] is not None]
    assert len(ok) == 2 and all(e["error"] is None for e in ok)
    assert ok[0]["output"]["score"] == pytest.approx(ArticleFeatures(**FEATS).score())
    assert all(e["judged_at"] == dt.datetime(2026, 10, 9, 1, 2, 3, tzinfo=dt.UTC) and e["judged_at_exact"]
               for e in entries)
    assert all(e["batch_id"] == "b1" for e in entries)
    bad = [e for e in entries if e["output"] is None]
    assert bad[0]["error"].startswith("schema:") and bad[0]["usage"] == USAGE
    rows = {json.loads(line)["key"]: json.loads(line) for line in (tmp_path / "cache.jsonl").open()}
    assert {e["input_hash"] for e in ok} == {rows[e["key"]]["input_hash"] for e in ok}


def test_ledger_failure_leaves_files_untouched_and_the_batch_unprocessed(tmp_path: Path) -> None:
    pairs = [_pair(i) for i in range(2)]
    api = EndedAPI()
    j = _judge(tmp_path, api)
    j.ledger = FakeLedger(fail=True)
    with pytest.raises(RuntimeError, match="db down"):
        j.run(pairs, sample=10, stratify=["month"], seed=1)
    assert not (tmp_path / "cache.jsonl").exists() and not (tmp_path / "errors.jsonl").exists()
    state = json.loads((tmp_path / "state.json").read_text())
    assert [b["processed"] for b in state["batches"]] == [False]
    # DB 가 돌아오면 같은 배치를 다시 수집한다 — 새 배치를 만들지 않는다
    j2 = _judge(tmp_path, api)
    j2.ledger = FakeLedger()
    summary = j2.run(pairs, sample=10, stratify=["month"], seed=1)
    assert len(api.created) == 1 and summary["succeeded"] == 2


@pytest.mark.parametrize("collect_only", [False, True])
def test_resume_refuses_to_record_under_another_judge(tmp_path: Path, collect_only: bool) -> None:
    """저장된 런은 v2 로 제출됐는데 재개 플래그가 v2r3 이면 멈춘다 — 원장은 성공 행을 고치지 못한다."""
    from swing_it.news.judgments_db import V2R3_HAIKU55

    pairs = [_pair(i) for i in range(2)]
    api = EndedAPI()
    j = _judge(tmp_path, api)
    j.ledger = FakeLedger(fail=True)
    with pytest.raises(RuntimeError, match="db down"):
        j.run(pairs, sample=10, stratify=["month"], seed=1)
    j2 = _judge(tmp_path, api)
    j2.ledger = FakeLedger()
    j2.ledger.spec = V2R3_HAIKU55
    with pytest.raises(ValueError, match="v2-haiku55.*v2r3-haiku55"):
        j2.run(pairs, sample=10, stratify=["month"], seed=1, collect_only=collect_only)
    assert j2.ledger.calls == []
    state = json.loads((tmp_path / "state.json").read_text())
    assert [b["processed"] for b in state["batches"]] == [False]


def test_run_files_are_named_after_the_run(tmp_path: Path) -> None:
    j = BatchJudge(client=httpx.Client(), api_key=None, model="claude-haiku-5-5", cache=tmp_path / "judgments.jsonl",
                   errors=tmp_path / "errors.jsonl", state=tmp_path / "stage2.state.json", budget_usd=0)
    assert j.batches_log.name == "stage2.batches.log" and j.usage_log.name == "stage2.usage.jsonl"
    old = BatchJudge(client=httpx.Client(), api_key=None, model="claude-haiku-5-5", cache=tmp_path / "c", errors=tmp_path / "e",
                     state=tmp_path / "persistence_stage1_state.json", budget_usd=0)
    assert old.batches_log.name == "persistence_stage1_state.batches.log"


# --- 같은 판정을 두 번 사지 않는다 (2026-12-24 리뷰) ---------------------------------


class InterruptedCreate(FakeAPI):
    """배치는 만들어졌는데 응답을 받기 전에 Ctrl-C 가 온다."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        resp = super().__call__(request)
        if request.method == "POST" and self.posts == 1:
            raise KeyboardInterrupt
        return resp


def test_interrupt_during_create_is_remembered(tmp_path: Path) -> None:
    pairs, api = [_pair(i) for i in range(2)], InterruptedCreate()
    with pytest.raises(KeyboardInterrupt):
        _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    with pytest.raises(SubmitUncertain, match="b1"):
        _judge(tmp_path, api).run(pairs, sample=2, stratify=["month"], seed=1)
    assert api.posts == 1
    j = _judge(tmp_path, api)
    j.adopt_batch("b1")
    assert j.run(pairs, sample=2, stratify=["month"], seed=1)["succeeded"] == 2 and api.posts == 1


def test_second_process_is_refused_while_one_is_judging(tmp_path: Path) -> None:
    pytest.importorskip("fcntl")
    api = FakeAPI()
    first, second = _judge(tmp_path, api), _judge(tmp_path, api)
    with first.exclusive():
        with pytest.raises(judge_batch.JudgeBusy):
            second.run([_pair(1)], sample=1, stratify=["month"], seed=1)
        with pytest.raises(judge_batch.JudgeBusy):
            second.collect_pending()
        assert second.run([_pair(1)], sample=1, stratify=["month"], seed=1, dry_run=True)["sample"] == 1
    assert api.posts == 0
    assert second.run([_pair(1)], sample=1, stratify=["month"], seed=1)["succeeded"] == 1


def _named(tmp_path: Path, api: FakeAPI, run: str, chunk: int = 10_000) -> BatchJudge:
    j = _judge(tmp_path, api, chunk=chunk)
    j.state = tmp_path / f"{run}.state.json"
    return j


def test_overlapping_runs_do_not_buy_a_pair_twice(tmp_path: Path) -> None:
    pairs, api = [_pair(i) for i in range(4)], FakeAPI()
    kw = dict(sample=4, stratify=["month"], seed=1)
    _named(tmp_path, api, "a", chunk=2).run(pairs, max_submit=1, **kw)
    assert _named(tmp_path, api, "b").run(pairs, **kw)["submitted"] == 1   # 나머지 두 쌍
    done = _named(tmp_path, api, "a", chunk=2).run(pairs, **kw)
    assert done["submitted"] == 0 and done["chunks_left"] == 0 and api.posts == 2
    assert json.loads((tmp_path / "a.state.json").read_text())["run"]["completed"]


def test_pairs_in_flight_in_another_run_are_not_sampled(tmp_path: Path) -> None:
    pairs, api = [_pair(i) for i in range(3)], FakeAPI()
    a = _named(tmp_path, api, "a")
    a.collect = lambda entry: (_ for _ in ()).throw(KeyboardInterrupt)  # 제출만 하고 죽는다
    with pytest.raises(KeyboardInterrupt):
        a.run(pairs[:2], sample=2, stratify=["month"], seed=1)
    out = _named(tmp_path, api, "b").run(pairs, sample=3, stratify=["month"], seed=1)
    assert out["sample"] == 1 and out["in_flight_elsewhere"] == 2


def test_ledger_problem_stops_before_anything_is_bought(tmp_path: Path) -> None:
    api, j = FakeAPI(), None
    j = _judge(tmp_path, api)
    j.ledger = FakeLedger()

    def refuse(keys: list[str]) -> None:
        raise RuntimeError(f"unmapped {len(keys)}")

    j.ledger.preflight = refuse
    with pytest.raises(RuntimeError, match="unmapped 2"):
        j.run([_pair(i) for i in range(2)], sample=2, stratify=["month"], seed=1)
    assert api.posts == 0


def test_expired_requests_do_not_use_up_attempts(tmp_path: Path) -> None:
    api = FakeAPI(lambda _cid: {"type": "expired"})
    for i in range(judge_batch.MAX_ATTEMPTS):
        _judge(tmp_path, api).run([_pair(1)], sample=1, stratify=["month"], seed=1, new_run=i > 0)
    api.result_for = lambda _cid: {"type": "succeeded", "message": _msg(FEATS)}
    assert _judge(tmp_path, api).run([_pair(1)], sample=1, stratify=["month"], seed=1, new_run=True)["succeeded"] == 1


def test_torn_line_is_reported_and_skipped(tmp_path: Path) -> None:
    (tmp_path / "cache.jsonl").write_text('{"key": "x"}\n{"key": "to', encoding="utf-8")
    j, said = _judge(tmp_path, FakeAPI()), []
    j.log = said.append
    assert list(j.cached_rows()) == ["x"]
    assert "cache.jsonl:2" in said[0]


def test_another_runs_batch_is_not_mistaken_for_the_lost_create(tmp_path: Path) -> None:
    """요청이 나가기 전에 멈춘 런을, 같은 크기의 다른 런 배치가 영영 막던 경우."""
    api, dropped = FakeAPI(), []

    def drop_first(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and not dropped:
            dropped.append(1)
            raise KeyboardInterrupt
        return api(request)

    kw = dict(sample=1, stratify=["month"], seed=1)
    with pytest.raises(KeyboardInterrupt):
        _named(tmp_path, drop_first, "a").run([_pair(1)], **kw)
    _named(tmp_path, api, "b").run([_pair(2)], **kw)
    with pytest.raises(ValueError, match="another run"):
        _named(tmp_path, api, "a").adopt_batch("b1")
    assert _named(tmp_path, api, "a").run([_pair(1)], **kw)["succeeded"] == 1 and api.posts == 2


def test_resume_waits_for_pairs_another_run_has_submitted(tmp_path: Path) -> None:
    pairs, api = [_pair(i) for i in range(2)], FakeAPI()
    kw = dict(sample=2, stratify=["month"], seed=1)
    _named(tmp_path, api, "a", chunk=1).run(pairs, max_submit=1, **kw)
    b = _named(tmp_path, api, "b")
    b.collect = lambda entry: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        b.run(pairs, **kw)
    assert _named(tmp_path, api, "a", chunk=1).run(pairs, **kw)["chunks_left"] == 1 and api.posts == 2
    _named(tmp_path, api, "b").collect_pending()
    assert _named(tmp_path, api, "a", chunk=1).run(pairs, **kw)["chunks_left"] == 0 and api.posts == 2
