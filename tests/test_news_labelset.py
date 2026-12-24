"""의미 정답지 도구 — 요청 모양·사건 정의·LLM 없는 기준선·호출 오류·재개. 네트워크 없음(httpx.MockTransport·가짜 post)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from swing_it.news import labelset
from swing_it.news.judge import SubmitUncertain
from swing_it.news.prompt import _SYSTEM, RUBRIC, build_prompt

P = {"key": "k|005930", "code": "005930", "name": "삼성전자", "market": "거래소", "sector": "전기/전자",
     "title": "삼성전자, 美 공장 증설", "body": "삼성전자가 증설한다.", "category": None}
#: 교사 라벨(채점에 쓰는 다섯 필드)과, 모델 답으로 돌려줄 v2 스키마 전체 필드.
TEACH = {"subject": "main", "persistence": "multi_quarter", "sentiment_direction": 1, "freshness": "new",
         "reports_price_move": False}
FEATS = {**TEACH, "material_type": "수주", "specificity": 3, "surprise": 1, "sentiment_strength": 2,
         "scale_vs_size": "medium"}
CACHED = {"type": "ephemeral"}


def _system_user(p: dict = P) -> tuple[str, str]:
    return build_prompt(code=p["code"], name=p["name"], market=p["market"], sector=p["sector"],
                        title=p["title"], body=p["body"], category=None)


def test_haiku_request_v2_is_the_live_prompt_with_thinking_off(tmp_path, monkeypatch) -> None:
    req = labelset.haiku_request(P, "v2")
    system, user = _system_user()
    assert req == {"model": "claude-haiku-5-5", "max_tokens": 400,
                   "system": [{"type": "text", "text": system, "cache_control": CACHED}],
                   "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": user}]}
    assert "temperature" not in req


def test_haiku_request_file_variant_appends_stripped_addendum(tmp_path, monkeypatch) -> None:
    (tmp_path / "r9.txt").write_text("\n보충 정의\n", encoding="utf-8")
    monkeypatch.setattr(labelset, "PROMPTS", tmp_path)
    assert labelset.haiku_request(P, "r9")["system"][0]["text"] == _SYSTEM + "\n\n보충 정의"


def test_haiku_request_v3_model_input_is_unchanged_by_the_block_form() -> None:
    """예전 v3 = 평문 ``system + V3_EXTRA`` — 블록으로 감싸도 모델이 읽는 텍스트는 같다."""
    system, _ = _system_user()
    assert labelset.haiku_request(P, "v3")["system"][0]["text"] == system + labelset.V3_EXTRA


def test_event_definition_matches_the_prereg() -> None:
    ev = {"subject": "main", "sentiment_direction": 1, "freshness": "new", "reports_price_move": False}
    assert labelset.is_event(ev)
    assert not labelset.is_event({**ev, "freshness": "repeat"})
    assert not labelset.is_event({**ev, "reports_price_move": True})
    assert not labelset.is_event({**ev, "subject": "partial"})
    assert not labelset.is_event({**ev, "sentiment_direction": 0})


def test_rules_baseline_uses_text_only() -> None:
    lab = labelset.rules_label(P)
    assert lab["subject"] == "main" and lab["persistence"] == "multi_quarter" and lab["sentiment_direction"] == 1
    assert labelset.rules_label({**P, "title": "삼성전자 상한가"})["reports_price_move"] is True


def test_teacher_rubric_is_the_shared_constant() -> None:
    assert labelset.RUBRIC is RUBRIC


def test_report_needs_no_haiku45_baseline_by_default(capsys) -> None:
    """2026-10-12 Haiku 5.5 단일화 — 4.5 기준선은 기본 끔. 표본 행에 v45 가 없어도 채점은 돈다."""
    ev = {"subject": "main", "persistence": "multi_quarter", "sentiment_direction": 1, "freshness": "new",
          "reports_price_move": False}
    sample = {"k": {"key": "k"}}
    summ = labelset.report(["k"], {"k": ev}, {"k": ev}, sample, "t")
    assert summ["event_f1"] == 1.0 and "haiku45" not in capsys.readouterr().out
    labelset.report(["k"], {"k": ev}, {"k": ev}, sample, "t", baseline45=True)  # v45 없으면 그 열만 건너뛴다
    assert "건너뜀" in capsys.readouterr().out
    sample45 = {"k": {"key": "k", "v45": ev}}
    labelset.report(["k"], {"k": ev}, {"k": ev}, sample45, "t", baseline45=True)
    assert "haiku45 F1 1.000" in capsys.readouterr().out


def test_report_unconditional_accuracy_counts_failures_as_wrong(capsys) -> None:
    """조건부 열은 파싱 성공 쌍만, 무조건부 열(acc_all_*)은 n 전체가 분모 — 실패가 많은 변형이 유리해지지 않는다."""
    sample = {"a": {"key": "a"}, "b": {"key": "b"}}
    summ = labelset.report(["a", "b"], {"a": TEACH, "b": TEACH}, {"a": TEACH, "b": None}, sample, "t")
    assert summ["parsed"] == 1 and summ["failed"] == 1
    assert summ["acc_subject"] == 1.0 and summ["acc_all_subject"] == 0.5
    assert set(labelset.FIELDS) == {k[len("acc_all_"):] for k in summ if k.startswith("acc_all_")}
    assert "failed=1" in capsys.readouterr().out


# --- 동기 호출(--sync): 비재시도 오류는 멈춘다 ------------------------------------------------


def _fake_post(monkeypatch, statuses: list[int], answer: dict | None = None) -> SimpleNamespace:
    """``httpx.post`` 를 상태 코드 순서대로 응답하는 가짜로 바꾸고, 호출 본문·대기를 기록한다."""
    rec = SimpleNamespace(bodies=[], waits=[])
    queue = list(statuses)

    def fake_post(url, **kw):
        rec.bodies.append(kw["json"])
        status = queue.pop(0) if len(queue) > 1 else queue[0]
        payload = _msg(answer or FEATS) if status == 200 else {"type": "error", "error": {"type": "x"}}
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(labelset.httpx, "post", fake_post)
    monkeypatch.setattr(time, "sleep", rec.waits.append)
    return rec


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_post_raises_on_a_non_retryable_status_without_retrying(monkeypatch, status) -> None:
    rec = _fake_post(monkeypatch, [status])
    with pytest.raises(httpx.HTTPStatusError):
        labelset._post({})
    assert len(rec.bodies) == 1 and rec.waits == []


def test_post_retries_503_then_returns_the_answer(monkeypatch) -> None:
    rec = _fake_post(monkeypatch, [503, 503, 200])
    assert labelset._text(labelset._post({})) == json.dumps(FEATS, ensure_ascii=False)
    assert len(rec.bodies) == 3 and rec.waits == [5, 10]


# --- eval / teacher 실행: 표본·교사 파일을 tmp 에 두고 CLI 로 부른다 -----------------------


def _msg(payload: dict) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "usage": {"input_tokens": 10, "output_tokens": 5}, "stop_reason": "end_turn"}


@pytest.fixture
def lab(tmp_path, monkeypatch) -> SimpleNamespace:
    """표본 3쌍(train)·교사 라벨 3개를 tmp 에 쓰고 모듈 경로를 그쪽으로 돌린다."""
    keys = [f"k{i}|005930" for i in range(3)]
    (tmp_path / "sample.jsonl").write_text(
        "".join(json.dumps({**P, "key": k, "split": "train"}, ensure_ascii=False) + "\n" for k in keys),
        encoding="utf-8")
    (tmp_path / "teacher.jsonl").write_text(
        "".join(json.dumps({"key": k, "teacher": TEACH}) + "\n" for k in keys), encoding="utf-8")
    monkeypatch.setattr(labelset, "LABELSET", tmp_path)
    monkeypatch.setattr(labelset, "SAMPLE", tmp_path / "sample.jsonl")
    monkeypatch.setattr(labelset, "TEACHER", tmp_path / "teacher.jsonl")
    monkeypatch.setattr(labelset, "RUNS", tmp_path / "runs")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    return SimpleNamespace(keys=keys, tmp=tmp_path, out=tmp_path / "runs" / "v2_train_r1.jsonl")


def _out_rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def test_eval_sync_401_stops_and_writes_no_row(lab, monkeypatch, capsys) -> None:
    rec = _fake_post(monkeypatch, [401])
    with pytest.raises(httpx.HTTPStatusError):
        labelset.main(["eval", "--sync", "--workers", "1"])
    assert _out_rows(lab.out) == []
    assert len(rec.bodies) == 1  # 재시도도, 다음 쌍 호출도 없다(workers 1)
    assert "Batch API" in capsys.readouterr().err  # --sync 경고


def test_eval_sync_body_follows_the_news_llm_rules(lab, monkeypatch) -> None:
    rec = _fake_post(monkeypatch, [200])
    labelset.main(["eval", "--sync", "--workers", "1"])
    body = rec.bodies[0]
    assert body["model"] == "claude-haiku-5-5" and body["thinking"] == {"type": "disabled"}
    assert "temperature" not in body
    assert body["system"] == [{"type": "text", "text": _system_user()[0], "cache_control": CACHED}]
    assert sorted(r["key"] for r in _out_rows(lab.out) if r["v"]) == lab.keys


# --- Message Batches(기본) — MockTransport -----------------------------------------------


class FakeBatches:
    """Message Batches 엔드포인트 가짜 — 생성·조회(바로 ended)·결과·목록."""

    def __init__(self, create_status: int = 200, answer=None) -> None:
        self.create_status = create_status
        self.answer = answer or (lambda cid, params: {"type": "succeeded", "message": _msg(FEATS)})
        self.created: list[list[dict]] = []
        self.posts = 0

    def ids(self, i: int = -1) -> set[str]:
        return {r["custom_id"] for r in self.created[i]}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v1/messages/batches":
            self.posts += 1
            if self.create_status != 200:
                return httpx.Response(self.create_status, json={"type": "error", "error": {"type": "x"}})
            self.created.append(json.loads(request.content)["requests"])
            return httpx.Response(200, json={"id": f"b{len(self.created)}", "processing_status": "in_progress"})
        if request.method == "GET" and path == "/v1/messages/batches":
            return httpx.Response(200, json={"data": []})
        if request.method == "GET" and path.endswith("/results"):
            reqs = self.created[int(path.split("/")[-2][1:]) - 1]
            lines = [json.dumps({"custom_id": r["custom_id"], "result": self.answer(r["custom_id"], r["params"])},
                                ensure_ascii=False) for r in reqs]
            return httpx.Response(200, text="\n".join(lines) + "\n")
        if request.method == "GET" and path.startswith("/v1/messages/batches/"):
            bid = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={
                "id": bid, "processing_status": "ended", "ended_at": "2026-12-07T00:00:00Z",
                "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"})
        return httpx.Response(404)


def _use(monkeypatch, api: FakeBatches) -> FakeBatches:
    monkeypatch.setattr(labelset, "_client", lambda: httpx.Client(transport=httpx.MockTransport(api)))
    return api


def test_eval_batch_request_body_follows_the_news_llm_rules(lab, monkeypatch) -> None:
    api = _use(monkeypatch, FakeBatches())
    labelset.main(["eval"])
    assert api.posts == 1 and api.ids(0) == {k.replace("|", "_") for k in lab.keys}
    params = api.created[0][0]["params"]
    assert params["model"] == "claude-haiku-5-5" and params["thinking"] == {"type": "disabled"}
    assert "temperature" not in params and params["max_tokens"] == 400
    assert params["system"] == [{"type": "text", "text": _system_user()[0], "cache_control": CACHED}]
    assert sorted(r["key"] for r in _out_rows(lab.out) if r["v"]) == lab.keys
    summ = json.loads((lab.tmp / "runs" / "summary.jsonl").read_text().splitlines()[-1])
    assert summ["acc_all_subject"] == 1.0 and summ["failed"] == 0 and summ["fail_reasons"] == {}
    state = json.loads((lab.tmp / "runs" / "v2_train_r1.state.json").read_text())
    assert [b["processed"] for b in state["batches"]] == [True]
    labelset.main(["eval"])  # 다 끝난 실행을 다시 돌리면 아무것도 제출하지 않는다
    assert api.posts == 1


def test_eval_batch_create_401_raises_and_writes_no_row(lab, monkeypatch) -> None:
    api = _use(monkeypatch, FakeBatches(create_status=401))
    with pytest.raises(httpx.HTTPStatusError):
        labelset.main(["eval"])
    assert api.posts == 1 and _out_rows(lab.out) == []


def test_results_of_another_batch_stop_the_run(lab, monkeypatch) -> None:
    """다른 배치를 채택하면 결과에 우리 요청이 없다. 오류 행을 적고 끝난 것으로 표시하면 다음 실행이 다시 과금한다."""
    api = FakeBatches()

    def foreign(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/results"):
            return httpx.Response(200, text=json.dumps({"custom_id": "someone-else", "result": {"type": "canceled"}}) + "\n")
        return api(request)

    _use(monkeypatch, foreign)
    with pytest.raises(ValueError, match="wrong batch"):
        labelset.main(["eval"])
    assert _out_rows(lab.out) == []
    state = json.loads((lab.tmp / "runs" / "v2_train_r1.state.json").read_text())
    assert not any(b.get("processed") for b in state["batches"])


def test_eval_batch_create_500_is_never_retried(lab, monkeypatch) -> None:
    api = _use(monkeypatch, FakeBatches(create_status=500))
    with pytest.raises(SubmitUncertain):
        labelset.main(["eval"])
    assert api.posts == 1 and _out_rows(lab.out) == []


def test_eval_resume_retries_api_failures_and_optionally_unknown_none_rows(lab, monkeypatch, capsys) -> None:
    """재개 규칙: api 실패 행은 다시 묻고, schema 실패(모델이 답함)는 다시 묻지 않으며(best-of-n 금지),
    사유 없는 옛 None 행은 --retry-unknown 일 때만 다시 묻는다."""
    k0, k1, k2 = lab.keys
    lab.out.parent.mkdir(parents=True)
    lab.out.write_text(
        json.dumps({"key": k0, "v": None}) + "\n"
        + json.dumps({"key": k1, "v": None, "error": "api: errored: {}"}) + "\n"
        + json.dumps({"key": k2, "v": None, "error": "schema: SchemaError: x"}) + "\n")
    api = _use(monkeypatch, FakeBatches())
    labelset.main(["eval"])
    assert api.ids() == {k1.replace("|", "_")}
    out = capsys.readouterr().out
    assert "--retry-unknown" in out and "'unknown': 1" in out and "'schema': 1" in out
    labelset.main(["eval", "--retry-unknown"])
    assert api.ids() == {k0.replace("|", "_")} and len(api.created) == 2
    last = {r["key"]: r for r in _out_rows(lab.out)}
    assert last[k0]["v"] and last[k1]["v"] and last[k2]["v"] is None
    summ = json.loads((lab.tmp / "runs" / "summary.jsonl").read_text().splitlines()[-1])
    assert summ["fail_reasons"] == {"schema": 1} and summ["acc_all_subject"] == round(2 / 3, 4)


def test_eval_batch_errored_result_is_recorded_as_a_retryable_api_failure(lab, monkeypatch) -> None:
    bad = lab.keys[0].replace("|", "_")

    def answer(cid, params):
        if cid == bad:
            return {"type": "errored", "error": {"type": "error", "error": {"type": "overloaded_error"}}}
        return {"type": "succeeded", "message": _msg(FEATS)}

    api = _use(monkeypatch, FakeBatches(answer=answer))
    labelset.main(["eval"])
    row = {r["key"]: r for r in _out_rows(lab.out)}[lab.keys[0]]
    assert row["v"] is None and row["error"].startswith("api: errored")
    assert labelset.needs_call(row)
    api.answer = lambda cid, params: {"type": "succeeded", "message": _msg(FEATS)}
    labelset.main(["eval"])
    assert api.ids() == {bad}


def test_teacher_batch_retries_error_rows_with_a_cached_system(lab, monkeypatch) -> None:
    k0, k1, k2 = lab.keys
    lab.tmp.joinpath("teacher.jsonl").write_text(
        json.dumps({"key": k0, "teacher": TEACH}) + "\n"
        + json.dumps({"key": k1, "error": "ValueError: "}) + "\n")
    api = _use(monkeypatch, FakeBatches(
        answer=lambda cid, params: {"type": "succeeded", "message": _msg({**FEATS, "rationale": "r"})}))
    labelset.main(["teacher"])
    assert api.ids() == {k1.replace("|", "_"), k2.replace("|", "_")}  # error 행(k1)은 다시, 라벨 있는 k0 은 건너뜀
    params = api.created[0][0]["params"]
    assert params["model"] == labelset.TEACHER_MODEL and "temperature" not in params
    assert params["system"][0]["cache_control"] == CACHED and RUBRIC in params["system"][0]["text"]
    labelled = {r["key"]: r for r in _out_rows(lab.tmp / "teacher.jsonl") if "teacher" in r}
    assert set(labelled) == set(lab.keys) and labelled[k1]["teacher"]["rationale"] == "r"


def test_eval_refuses_answers_to_another_prompt(lab, monkeypatch, capsys) -> None:
    """프롬프트 파일을 고치고 같은 변형 이름으로 다시 돌리면, 옛 답의 점수가 새 프롬프트 점수로 적혔다."""
    monkeypatch.setattr(labelset, "PROMPTS", lab.tmp)
    (lab.tmp / "r9.txt").write_text("보충 하나", encoding="utf-8")
    api = _use(monkeypatch, FakeBatches())
    labelset.main(["eval", "--variant", "r9"])
    labelset.main(["eval", "--variant", "r9"])
    summary = lab.tmp / "runs" / "summary.jsonl"
    assert len(_out_rows(summary)) == 2
    (lab.tmp / "r9.txt").write_text("보충 둘", encoding="utf-8")
    with pytest.raises(SystemExit, match="다른 프롬프트"):
        labelset.main(["eval", "--variant", "r9"])
    assert api.posts == 1 and len(_out_rows(summary)) == 2


def test_eval_refuses_an_uncollected_batch_of_another_prompt(lab, monkeypatch) -> None:
    monkeypatch.setattr(labelset, "PROMPTS", lab.tmp)
    (lab.tmp / "r9.txt").write_text("보충 하나", encoding="utf-8")
    api = _use(monkeypatch, FakeBatches())
    real = labelset._submit_batches

    def submit_then_die(bj, todo):
        real(bj, todo)
        raise KeyboardInterrupt

    monkeypatch.setattr(labelset, "_submit_batches", submit_then_die)
    with pytest.raises(KeyboardInterrupt):
        labelset.main(["eval", "--variant", "r9"])
    (lab.tmp / "r9.txt").write_text("보충 둘", encoding="utf-8")
    with pytest.raises(SystemExit, match="다른 프롬프트"):
        labelset.main(["eval", "--variant", "r9"])
    assert api.posts == 1
