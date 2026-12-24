"""뉴스 판정 보조 — prompt 파싱·점수, prefilter 경계, judge 순수 함수와 HTTP 실패(MockTransport, 네트워크 없음)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import httpx
import pytest

from swing_it.news.judge import (
    BatchJudge,
    add_usage,
    check_model,
    counts_as_attempt,
    custom_id_of,
    estimate_cost,
    prices_for,
    stratified_sample,
    system_text,
)
from swing_it.news.prefilter import STAGE1, PairFilter, bracket_tag, index_token, roundup_tag, skip_reason
from swing_it.news.prompt import (
    ArticleFeatures,
    SchemaError,
    _extract_json_object,
    parse_features,
    read_addendum,
    system_with_addendum,
)
from swing_it.settings import JUDGE_HTTP

MODEL = "claude-haiku-5-5"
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


def _feat(**kw) -> ArticleFeatures:
    return ArticleFeatures(**{**FEATS, **kw})


# --- prompt: magnitude / score ----------------------------------------------

def test_magnitude_bounds_and_midpoint():
    # 최대 원점수 = 0.5·2 + 0.3·3 + 0.2·3 = 2.5
    assert _feat(persistence="structural", scale_vs_size="large", specificity=3).magnitude() == pytest.approx(1.0)
    assert _feat(persistence="one_off", scale_vs_size="unknown", specificity=0).magnitude() == pytest.approx(0.0)
    assert _feat().magnitude() == pytest.approx(1.7 / 2.5)  # 0.5·1 + 0.3·2 + 0.2·3


@pytest.mark.parametrize("kw, expected", [
    ({"sentiment_direction": -1, "sentiment_strength": 3, "persistence": "structural", "scale_vs_size": "large"}, -1.0),
    ({"sentiment_direction": -1, "sentiment_strength": 3, "persistence": "structural", "scale_vs_size": "large",
      "freshness": "repeat"}, -0.5),
    ({"sentiment_strength": 3, "persistence": "one_off", "scale_vs_size": "unknown", "specificity": 0}, 0.5),
    ({"sentiment_strength": 0}, 0.0),
    ({"subject": "mention", "sentiment_strength": 3}, 0.0),
    ({"subject": "partial", "sentiment_strength": 3, "persistence": "one_off", "scale_vs_size": "unknown",
      "specificity": 0, "freshness": "follow_up"}, 0.5),
])
def test_score_by_hand(kw, expected):
    assert _feat(**kw).score() == pytest.approx(expected)


# --- prompt: parse_features --------------------------------------------------

def test_parse_features_coerces_strings_and_whitespace():
    raw = {**FEATS, "specificity": " 3 ", "sentiment_direction": "-1", "reports_price_move": " TRUE ",
           "subject": " main ", "extra_field": "무시"}
    f = parse_features(raw)
    assert f.specificity == 3 and f.sentiment_direction == -1
    assert f.reports_price_move is True and f.subject == "main"


@pytest.mark.parametrize("field, value", [
    ("surprise", "2.0"),
    ("surprise", 2.0),
    ("specificity", True),
    ("reports_price_move", 1),
    ("reports_price_move", "yes"),
    ("subject", "Main"),
    ("sentiment_direction", 2),
])
def test_parse_features_rejects_values_it_cannot_read_exactly(field, value):
    with pytest.raises(SchemaError):
        parse_features({**FEATS, field: value})


def test_extract_json_object_nested_with_prose():
    assert _extract_json_object('설명 {"x": {"y": 1}} 끝 {"z": 2}') == {"x": {"y": 1}}


@pytest.mark.parametrize("text, match", [
    ("{'a': 1}", "JSON parse failed"),
    ('{"a": 1', "Unterminated"),
    ("", "No JSON object"),
])
def test_extract_json_object_errors(text, match):
    with pytest.raises(SchemaError, match=match):
        _extract_json_object(text)


def test_parse_features_names_the_missing_field():
    with pytest.raises(SchemaError, match="Missing field: scale_vs_size"):
        parse_features(json.dumps({k: v for k, v in FEATS.items() if k != "scale_vs_size"}))


def test_read_addendum_strips_and_treats_blank_as_none(tmp_path: Path):
    p = tmp_path / "r.txt"
    p.write_text("  보충 규칙  \n", encoding="utf-8")
    assert read_addendum(p) == "보충 규칙"
    assert read_addendum(str(p)) == "보충 규칙"
    blank = tmp_path / "blank.txt"
    blank.write_text(" \n\t\n", encoding="utf-8")
    assert read_addendum(blank) is None
    with pytest.raises(FileNotFoundError):
        read_addendum(tmp_path / "missing.txt")
    assert system_with_addendum("S", "") == "S"


# --- prefilter ---------------------------------------------------------------

def test_bracket_tag_length_limit_and_empty():
    assert bracket_tag("[" + "가" * 24 + "] 제목") == "가" * 24
    assert bracket_tag("[" + "가" * 25 + "] 제목") is None
    assert bracket_tag("[] 제목") is None
    assert bracket_tag("(특징주) 제목") == "특징주"
    assert bracket_tag("제목 [특징주]") is None  # 맨 앞만 본다


def test_roundup_tag_dated_variants_and_padding():
    assert roundup_tag("[ 표 ] 외국인 순매수") == "표"
    assert roundup_tag("[0519마감] 코스피") == "0519마감"
    assert roundup_tag("[1234개장] 코스닥") == "1234개장"
    assert roundup_tag("[519마감체크] 코스피") is None  # 숫자 4자리만


def test_index_token_is_deterministic_when_both_indices_appear():
    title = "코스피·코스닥 동반 상승"
    assert index_token(title, 5, 5) == "코스닥"  # 정렬 순서 — 집합 순회 순서에 기대지 않는다
    assert index_token(title, 5, 0) is None
    assert skip_reason(title, 5) == "index:코스닥:5"


def test_custom_swing_tag_set_replaces_the_default():
    cfg = PairFilter(swing_tag_set=frozenset({"단독"}))
    assert skip_reason("[단독] 삼성전자 수주", None, cfg) == "swing:단독"
    assert skip_reason("[특징주] 삼성전자", None, cfg) is None
    assert cfg.describe()["swing_tag_set"] == ["단독"]
    assert STAGE1.describe() == {"roundup": True, "fanout_max": 11, "index_fanout_min": 5,
                                 "swing_tags": True, "swing_tag_set": "default"}


# --- judge: 순수 함수 --------------------------------------------------------

@pytest.mark.parametrize("row, expected", [
    ({"reason": "schema"}, True),
    ({"reason": "missing_result"}, True),
    ({"reason": "errored", "detail": {"error": {"type": "overloaded_error"}}}, True),
    ({"reason": "errored", "detail": {"error": {"type": "billing_error"}}}, False),
    ({"reason": "errored", "detail": {"error": {"type": "authentication_error"}}}, False),
    ({"reason": "errored", "detail": "text, not a dict"}, True),
    ({"reason": "errored"}, True),
])
def test_counts_as_attempt(row, expected):
    assert counts_as_attempt(row) is expected


def test_custom_id_and_model_checks():
    assert custom_id_of("uuid|005930") == "uuid_005930"
    assert custom_id_of("plain") == "plain"
    assert prices_for(MODEL) == (0.10, 0.50)
    with pytest.raises(ValueError, match="claude-haiku-4-5"):
        check_model("claude-haiku-4-5")
    with pytest.raises(ValueError):
        prices_for("unknown-model")


def test_system_text_plain_and_blocks():
    assert system_text({"system": "평문"}) == "평문"
    blocks = [{"type": "text", "text": "a"}, {"type": "image", "text": "x"}, {"text": "y"},
              {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]
    assert system_text({"system": blocks}) == "ab"


def test_add_usage_accumulates_and_treats_missing_as_zero():
    total: dict = {}
    add_usage(total, None)
    assert total == {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                     "output_tokens": 0}
    add_usage(total, {"input_tokens": 10, "output_tokens": "5", "cache_read_input_tokens": None})
    add_usage(total, {"input_tokens": 1})
    assert total["input_tokens"] == 11 and total["output_tokens"] == 5 and total["cache_read_input_tokens"] == 0


def test_estimate_cost_empty_and_uncached_by_hand():
    e = estimate_cost([], 4.0, 200)
    assert e == {"requests": 0, "input_tokens": 0, "cached_system_tokens": 0, "output_tokens": 0,
                 "usd": 0.0, "is_estimate": True}
    req = {"params": {"model": MODEL, "system": "abcd", "messages": [{"role": "user", "content": "efgh"}]}}
    e = estimate_cost([req], 1.0, 100)
    # (입력 8 토큰 × $0.10 + 출력 100 × $0.50) / 1e6 × 배치 0.5
    assert e["input_tokens"] == 8 and e["cached_system_tokens"] == 0 and e["output_tokens"] == 100
    assert e["usd"] == pytest.approx((8 * 0.10 + 100 * 0.50) / 1e6 * 0.5)


def test_stratified_sample_zero_and_all():
    pairs = [{"key": k, "month": "2026-09"} for k in ("b", "a", "c")]
    assert stratified_sample(pairs, 0, ["month"], seed=1) == []
    assert [p["key"] for p in stratified_sample(pairs, 3, ["month"], seed=1)] == ["a", "b", "c"]
    assert [p["key"] for p in stratified_sample(pairs, 99, ["month"], seed=1)] == ["a", "b", "c"]


# --- judge: BatchJudge 파일·HTTP --------------------------------------------

class Api:
    def __init__(self, statuses: list[int], body: dict | None = None, exc: Exception | None = None) -> None:
        self.statuses = statuses
        self.body = body or {}
        self.exc = exc
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.exc is not None:
            raise self.exc
        status = self.statuses[min(len(self.requests), len(self.statuses)) - 1]
        return httpx.Response(status, json=self.body)


def _judge(tmp_path: Path, api: Api, *, api_key: str | None = "k", state: str = "run1.state.json"):
    sleeps: list[float] = []
    logs: list[str] = []
    j = BatchJudge(
        client=httpx.Client(transport=httpx.MockTransport(api)),
        api_key=api_key,
        model=MODEL,
        cache=tmp_path / "cache.jsonl",
        errors=tmp_path / "errors.jsonl",
        state=tmp_path / state,
        budget_usd=1.0,
        sleep=sleeps.append,
        log=logs.append,
    )
    return j, sleeps, logs


URL = "https://api.anthropic.com/v1/x"


def test_batch_judge_refuses_an_unpriced_model(tmp_path: Path):
    with pytest.raises(ValueError):
        BatchJudge(client=httpx.Client(transport=httpx.MockTransport(Api([200]))), api_key="k",
                   model="claude-haiku-4-5", cache=tmp_path / "c", errors=tmp_path / "e", state=tmp_path / "s",
                   budget_usd=1.0)


def test_http_without_api_key_fails_before_any_request(tmp_path: Path):
    api = Api([200])
    j, _, _ = _judge(tmp_path, api, api_key=None)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        j._http("GET", URL)
    assert api.requests == []


def test_http_retries_a_transient_5xx_then_succeeds(tmp_path: Path):
    api = Api([503, 200], body={"ok": 1})
    j, sleeps, logs = _judge(tmp_path, api)
    resp = j._http("GET", URL)
    assert resp.status_code == 200 and resp.json() == {"ok": 1}
    assert len(api.requests) == 2 and sleeps == [5.0] and len(logs) == 1
    assert api.requests[0].headers["x-api-key"] == "k"
    assert api.requests[0].headers["anthropic-version"] == "2023-06-01"


def test_http_gives_up_after_six_attempts_with_doubling_backoff(tmp_path: Path):
    api = Api([500])
    j, sleeps, _ = _judge(tmp_path, api)
    with pytest.raises(httpx.HTTPStatusError):
        j._http("GET", URL)
    assert len(api.requests) == 6
    assert sleeps == [5.0, 10.0, 20.0, 40.0, 80.0]


def test_http_4xx_is_not_retried(tmp_path: Path):
    api = Api([404])
    j, sleeps, _ = _judge(tmp_path, api)
    with pytest.raises(httpx.HTTPStatusError):
        j._http("GET", URL)
    assert len(api.requests) == 1 and sleeps == []


def test_http_transport_error_is_retried_then_propagates(tmp_path: Path):
    """멱등 요청의 전송 오류는 5xx 와 같은 백오프로 다시 시도하고, 끝까지 안 되면 그대로 올린다."""
    api = Api([200], exc=httpx.ConnectError("refused"))
    j, sleeps, _ = _judge(tmp_path, api)
    with pytest.raises(httpx.ConnectError):
        j._http("GET", URL)
    assert len(api.requests) == JUDGE_HTTP.max_attempts and len(sleeps) == JUDGE_HTTP.max_attempts - 1


def test_count_tokens_posts_only_model_system_messages(tmp_path: Path):
    api = Api([200], body={"input_tokens": 1234})
    j, _, _ = _judge(tmp_path, api)
    req = {"params": {"model": MODEL, "system": "S", "messages": [{"role": "user", "content": "u"}],
                      "max_tokens": 400, "thinking": {"type": "disabled"}}}
    assert j.count_tokens(req) == 1234
    (sent,) = api.requests
    assert sent.method == "POST" and sent.url.path == "/v1/messages/count_tokens"
    assert set(json.loads(sent.content)) == {"model", "system", "messages"}


def test_failure_counts_dedupe_and_skip_non_attempts(tmp_path: Path):
    j, _, _ = _judge(tmp_path, Api([200]))
    assert j.failure_counts() == Counter()  # 파일 없음
    rows = [
        {"key": "a", "batch_id": "b1", "reason": "schema"},
        {"key": "a", "batch_id": "b1", "reason": "schema"},
        {"key": "a", "batch_id": "b2", "reason": "missing_result"},
        {"key": "b", "batch_id": "b1", "reason": "errored", "detail": {"error": {"type": "billing_error"}}},
        {"key": "c", "reason": "errored", "detail": {"error": {"type": "overloaded_error"}}},
    ]
    lines = [json.dumps(r) for r in rows[:3]] + [""] + [json.dumps(r) for r in rows[3:]]
    (tmp_path / "errors.jsonl").write_text("\n".join(lines) + "\n")
    assert j.failure_counts() == Counter({"a": 2, "c": 1})


def test_run_file_names_follow_the_state_file(tmp_path: Path):
    j, _, _ = _judge(tmp_path, Api([200]))
    assert j.usage_log == tmp_path / "run1.usage.jsonl"
    assert j.batches_log == tmp_path / "run1.batches.log"
    old, _, _ = _judge(tmp_path, Api([200]), state="old.json")
    assert old.usage_log == tmp_path / "old.usage.jsonl"


def test_state_round_trip_creates_parent_dirs(tmp_path: Path):
    j, _, _ = _judge(tmp_path, Api([200]), state="deep/er/run.state.json")
    assert j._load_state() == {"batches": []}
    j._save_state({"batches": [{"id": "b1"}]})
    assert j._load_state() == {"batches": [{"id": "b1"}]}
    assert not (tmp_path / "deep" / "er" / "run.state.tmp").exists()


def test_cached_rows_groups_by_key_and_skips_blank_lines(tmp_path: Path):
    j, _, _ = _judge(tmp_path, Api([200]))
    assert j.cached_rows() == {}
    (tmp_path / "cache.jsonl").write_text(
        '{"key": "k1", "v": 1}\n\n{"key": "k2", "v": 3}\n{"key": "k1", "v": 2}\n', encoding="utf-8")
    rows = j.cached_rows()
    assert [r["v"] for r in rows["k1"]] == [1, 2] and [r["v"] for r in rows["k2"]] == [3]
