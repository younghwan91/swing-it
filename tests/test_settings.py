"""swing_it.settings·schemas — 환경 변수 읽기 시점·우선순위, HTTP 정책 값, TypedDict 키. DB·네트워크 불요.

HTTP 정책의 기대값은 리팩터 전 호출 지점에 박혀 있던 리터럴을 그대로 적는다 — 설정 파일 쪽 값이 조용히 바뀌면 여기서 깨진다.
"""

from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pytest

from swing_it.features import catalysts
from swing_it.news import judge, labelset
from swing_it.schemas import (
    BatchRequest,
    BatchRequestParams,
    BatchStateEntry,
    CostEstimate,
    ICSummary,
    IndexSummary,
    LabelFields,
    MessagesRequest,
    SurvivorshipReport,
    UncertainSubmit,
)
from swing_it.settings import (
    ENV_ANTHROPIC_API_KEY,
    ENV_KR_QUANT_DB,
    ENV_OMP_NUM_THREADS,
    ENV_SWING_DART_DBS,
    JUDGE_BATCH_CHUNK,
    JUDGE_CREATE_HTTP,
    JUDGE_HTTP,
    LABELSET_HTTP,
    HttpPolicy,
    Settings,
    load_settings,
)
from swing_it.storage import db_default, default_db_path, load_env_db
from swing_it.validation.ic import ic_summary
from swing_it.validation.universe_hygiene import survivorship_report

_ALL = (ENV_KR_QUANT_DB, ENV_ANTHROPIC_API_KEY, ENV_SWING_DART_DBS, ENV_OMP_NUM_THREADS)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """설정이 읽는 변수를 모두 지우고 빈 작업 디렉터리로 옮긴다(끝나면 원래대로).

    setenv 를 먼저 거는 까닭: 없는 변수의 delenv 는 되돌리기를 등록하지 않아, 테스트 안에서 ``load_env_db`` 가
    os.environ 에 직접 쓴 값이 다음 테스트로 샌다.
    """
    for name in _ALL:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- Settings -----------------------------------------------------------------------


def test_env_var_names_are_the_ones_the_call_sites_used():
    assert _ALL == ("KR_QUANT_DB", "ANTHROPIC_API_KEY", "SWING_DART_DBS", "OMP_NUM_THREADS")


def test_unset_variables_are_none(clean_env):
    assert load_settings() == Settings(None, None, None, None)


def test_reads_the_environment_at_call_time_not_import_time(clean_env, monkeypatch):
    monkeypatch.setenv("KR_QUANT_DB", "postgresql://a/db")
    assert load_settings().kr_quant_db == "postgresql://a/db"
    monkeypatch.setenv("KR_QUANT_DB", "postgresql://b/db")
    assert load_settings().kr_quant_db == "postgresql://b/db"
    monkeypatch.delenv("KR_QUANT_DB")
    assert load_settings().kr_quant_db is None


def test_empty_value_is_kept_as_empty_string(clean_env, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "")
    monkeypatch.setenv("SWING_DART_DBS", "")
    s = load_settings()
    assert s.omp_num_threads == "" and s.swing_dart_dbs == ""


def test_explicit_mapping_replaces_the_process_environment(clean_env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-os")
    s = load_settings(environ={"ANTHROPIC_API_KEY": "from-map", "SWING_DART_DBS": "x.db"})
    assert s.anthropic_api_key == "from-map"
    assert s.swing_dart_dbs == "x.db"
    assert s.kr_quant_db is None and s.omp_num_threads is None
    assert load_settings(environ={}) == Settings()


def test_settings_are_frozen():
    s = load_settings(environ={})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.kr_quant_db = "x"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        JUDGE_HTTP.max_attempts = 1  # type: ignore[misc]


def test_repr_hides_the_dsn_and_the_api_key():
    s = load_settings(environ={"KR_QUANT_DB": "postgresql://u:secret@h/db", "ANTHROPIC_API_KEY": "sk-secret"})
    assert "secret" not in repr(s)


# --- storage (KR_QUANT_DB) behaves as before ---------------------------------------


def test_db_default_unset_or_empty_falls_back_to_local_sqlite(clean_env, monkeypatch):
    (clean_env / ".env").write_text("KR_QUANT_DB=postgresql://file/db\n", encoding="utf-8")
    assert db_default() == str(default_db_path())
    monkeypatch.setenv("KR_QUANT_DB", "")
    assert db_default() == str(default_db_path())


def test_db_default_uses_the_environment(clean_env, monkeypatch):
    monkeypatch.setenv("KR_QUANT_DB", "postgresql://env/db")
    assert db_default() == "postgresql://env/db"


def test_load_env_db_export_is_seen_by_the_next_settings_read(clean_env):
    (clean_env / ".env").write_text("KR_QUANT_DB='postgresql://file/db'\n", encoding="utf-8")
    assert load_settings().kr_quant_db is None
    assert load_env_db() == "postgresql://file/db"
    assert os.environ["KR_QUANT_DB"] == "postgresql://file/db"
    assert load_settings().kr_quant_db == "postgresql://file/db"
    assert db_default() == "postgresql://file/db"


# --- the other call sites -----------------------------------------------------------


def test_dart_db_paths_env_split_and_default(clean_env, monkeypatch):
    assert catalysts.dart_db_paths() == list(catalysts.DEFAULT_DART_DBS)
    monkeypatch.setenv("SWING_DART_DBS", "")
    assert catalysts.dart_db_paths() == list(catalysts.DEFAULT_DART_DBS)
    monkeypatch.setenv("SWING_DART_DBS", f"a.db{os.pathsep}{os.pathsep}b.db")
    assert catalysts.dart_db_paths() == ["a.db", "b.db"]


def test_judge_api_key_prefers_env_then_quant_airflow_dotenv(clean_env, monkeypatch):
    monkeypatch.setattr(judge, "REPO", clean_env / "swing-it")
    assert judge._api_key() is None
    (clean_env / "quant-airflow").mkdir()
    (clean_env / "quant-airflow" / ".env").write_text('OTHER=1\nANTHROPIC_API_KEY="file-key"\n')
    assert judge._api_key() == "file-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert judge._api_key() == "file-key"  # 빈 값은 없는 것과 같다
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert judge._api_key() == "env-key"


def test_labelset_key_requires_a_non_empty_env(clean_env, monkeypatch):
    with pytest.raises(SystemExit):
        labelset._key()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(SystemExit):
        labelset._key()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert labelset._key() == "env-key"


# --- HTTP policies = the pre-refactor literals -------------------------------------------


def test_judge_http_policy_matches_the_old_literals():
    # 옛 BatchJudge._http: delay = 5.0; range(6); timeout=120.0; (429, 500, 502, 503, 529); min(delay * 2, 300.0)
    assert JUDGE_HTTP == HttpPolicy(
        timeout_s=120.0, max_attempts=6, backoff_base_s=5.0, backoff_max_s=300.0, backoff_factor=2.0,
        backoff="exponential", retry_statuses=(429, 500, 502, 503, 529),
    )


def test_judge_create_policy_matches_the_old_literals():
    # 옛 submit: timeout=120.0, CREATE_429_DELAY = 60.0, CREATE_429_MAX_DELAY = 600.0, CREATE_429_RETRIES = 60, 429 만 재시도
    assert JUDGE_CREATE_HTTP == HttpPolicy(
        timeout_s=120.0, max_attempts=61, backoff_base_s=60.0, backoff_max_s=600.0, backoff_factor=2.0,
        backoff="exponential", retry_statuses=(429,),
    )
    assert judge.CREATE_429_DELAY == 60.0
    assert judge.CREATE_429_MAX_DELAY == 600.0
    assert judge.CREATE_429_RETRIES == 60
    assert judge.CHUNK == JUDGE_BATCH_CHUNK == 10_000


def test_labelset_policy_matches_the_old_literals():
    # 옛 _post: range(4); timeout=180; (429, 500, 502, 503, 529); time.sleep(5 * (attempt + 1)); attempt == 3 에서 포기
    assert LABELSET_HTTP == HttpPolicy(
        timeout_s=180, max_attempts=4, backoff_base_s=5, backoff_max_s=math.inf, backoff_factor=2.0,
        backoff="linear", retry_statuses=(429, 500, 502, 503, 529),
    )
    assert type(LABELSET_HTTP.timeout_s) is int and type(LABELSET_HTTP.backoff_base_s) is int
    assert [LABELSET_HTTP.backoff_base_s * (a + 1) for a in range(LABELSET_HTTP.max_attempts - 1)] == [5, 10, 15]


def test_labelset_post_retries_with_linear_waits_then_raises(monkeypatch):
    import time

    import httpx

    calls: list[dict] = []
    waits: list[float] = []

    def fake_post(url, **kw):
        calls.append(kw)
        return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(labelset.httpx, "post", fake_post)
    monkeypatch.setattr(time, "sleep", waits.append)
    with pytest.raises(httpx.HTTPStatusError):
        labelset._post({})
    assert len(calls) == 4 and {c["timeout"] for c in calls} == {180}
    assert waits == [5, 10, 15]


# --- schemas: keys equal what the producers write -----------------------------------------


P = {"key": "k|005930", "code": "005930", "name": "삼성전자", "market": "거래소", "sector": "전기/전자",
     "title": "삼성전자, 美 공장 증설", "body": "삼성전자가 증설한다.", "category": None}


def test_batch_request_keys():
    req = judge.build_request(P, "claude-haiku-5-5")
    assert set(req) == BatchRequest.__required_keys__
    assert set(req["params"]) == BatchRequestParams.__required_keys__
    assert BatchRequestParams.__required_keys__ == {"model", "system", "messages", "max_tokens", "thinking"}


def test_cost_estimate_keys():
    assert set(judge.estimate_cost([], 1.0, 200)) == CostEstimate.__required_keys__
    assert not CostEstimate.__optional_keys__


def test_state_entry_optional_keys():
    assert BatchStateEntry.__optional_keys__ == {"input_hashes", "usage", "measured_usd"}
    assert BatchStateEntry.__required_keys__ == {"id", "chunk", "custom_ids", "submitted_at", "processed"}
    assert UncertainSubmit.__required_keys__ == {
        "chunk", "requests", "attempted_at", "error", "custom_ids", "input_hashes"
    }


def test_labelset_record_keys():
    assert set(labelset.rules_label(P)) == LabelFields.__required_keys__ == set(labelset.FIELDS)
    assert set(labelset.haiku_request(P, "v2")) == MessagesRequest.__required_keys__


def test_validation_report_keys():
    assert set(ic_summary(np.array([]), np.array([]), 1)) == ICSummary.__required_keys__
    assert set(ic_summary(np.arange(5), np.linspace(0.0, 0.1, 5), 1)) == ICSummary.__required_keys__
    rep = survivorship_report(["a", "b"], [1, 2, 3], np.array([[1, 1, 1], [1, 1, 0]]))
    assert set(rep) == SurvivorshipReport.__required_keys__
    assert set(rep["first_seen_idx"]) == IndexSummary.__required_keys__
