"""CI 설정의 어긋남 감시 — ci.yml·.pre-commit-config.yaml·pyproject 가 서로 맞는지 본다.

세 파일은 같은 사실을 따로 적는다(ruff 버전, 린트 범위, 필수 상태 검사 이름). 한쪽만 고치면 CI 는 초록인 채로
로컬 훅과 CI 가 다른 판정을 내거나, 잡 이름이 바뀌어 main 의 필수 검사가 영영 "대기"로 남아 모든 PR 이 막힌다.

YAML 파서 없이 텍스트로 읽는다 — 이 시험은 표준 라이브러리만 쓴다(pyyaml 은 의존성이 아니다).
"""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
CI = REPO / ".github" / "workflows" / "ci.yml"
IDENTITY = REPO / ".github" / "workflows" / "commit-identity.yml"
PRE_COMMIT = REPO / ".pre-commit-config.yaml"
PYPROJECT = REPO / "pyproject.toml"

# main 의 브랜치 규칙이 요구하는 상태 검사 이름. 여기서 빠지거나 바뀌면 저장소 설정(ruleset)도 같이 고친다.
REQUIRED_CI_CHECKS = ("pipeline-mutations", "test (3.11)", "test (3.12)", "test (3.13)", "research")
REQUIRED_IDENTITY_CHECKS = ("check-identity",)

_JOB_HEADER = re.compile(r"^  ([A-Za-z0-9_-]+):[ \t]*$", re.MULTILINE)


def _jobs(text: str) -> dict[str, str]:
    """``jobs:`` 아래를 잡 id → 잡 본문 텍스트로 자른다."""
    m = re.search(r"^jobs:[ \t]*$", text, re.MULTILINE)
    assert m, "jobs: 가 없다"
    body = text[m.end():]
    heads = list(_JOB_HEADER.finditer(body))
    return {
        h.group(1): body[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(body)]
        for i, h in enumerate(heads)
    }


def _check_names(text: str) -> set[str]:
    """GitHub 이 붙이는 상태 검사 이름. ``name:`` 이 있으면 그것, 없으면 잡 id. 파이썬 매트릭스면 ``<이름> (<버전>)``."""
    names = set()
    for job_id, block in _jobs(text).items():
        nm = re.search(r"^    name:[ \t]*(.+?)[ \t]*$", block, re.MULTILINE)
        base = nm.group(1).strip("\"'") if nm else job_id
        mx = re.search(r"^\s+python-version:[ \t]*\[([^\]]*)\]", block, re.MULTILINE)
        if mx:
            names.update(f"{base} ({v})" for v in re.findall(r"[\"']?([0-9.]+)[\"']?", mx.group(1)))
        else:
            names.add(base)
    return names


def _ruff_pin() -> str:
    dev = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]["dev"]
    pins = [d.split("==", 1)[1].strip() for d in dev if re.match(r"ruff\s*==", d)]
    assert len(pins) == 1, f"dev extra 에 ruff== 핀이 하나여야 한다: {dev}"
    return pins[0]


def _pre_commit_repo(url: str) -> str:
    """``- repo: <url>`` 부터 다음 ``- repo:`` 전까지의 텍스트."""
    text = PRE_COMMIT.read_text(encoding="utf-8")
    m = re.search(rf"^  - repo:[ \t]*{re.escape(url)}[ \t]*$", text, re.MULTILINE)
    assert m, f"{url} 저장소가 .pre-commit-config.yaml 에 없다"
    nxt = re.search(r"^  - repo:", text[m.end():], re.MULTILINE)
    return text[m.end():m.end() + nxt.start()] if nxt else text[m.end():]


# --- 필수 상태 검사 ---------------------------------------------------------------

def test_required_ci_checks_still_exist():
    names = _check_names(CI.read_text(encoding="utf-8"))
    missing = [c for c in REQUIRED_CI_CHECKS if c not in names]
    assert not missing, f"필수 상태 검사가 ci.yml 에서 사라졌다: {missing} (지금 이름: {sorted(names)})"


def test_required_identity_check_still_exists():
    names = _check_names(IDENTITY.read_text(encoding="utf-8"))
    missing = [c for c in REQUIRED_IDENTITY_CHECKS if c not in names]
    assert not missing, f"필수 상태 검사가 commit-identity.yml 에서 사라졌다: {missing} (지금 이름: {sorted(names)})"


def test_check_name_parser_sees_matrix_and_name_override():
    """파서 자체 확인 — 이름 덮어쓰기와 매트릭스를 못 보면 위 두 시험은 아무것도 지키지 못한다."""
    sample = (
        "on: push\n"
        "jobs:\n"
        "  # 주석은 잡이 아니다\n"
        "  test:\n"
        "    runs-on: ubuntu-latest\n"
        "    strategy:\n"
        "      matrix:\n"
        '        python-version: ["3.11", "3.12"]\n'
        "    steps:\n"
        "      - name: step names are not job names\n"
        "  lint:\n"
        "    name: renamed\n"
        "    runs-on: ubuntu-latest\n"
    )
    assert _check_names(sample) == {"test (3.11)", "test (3.12)", "renamed"}


# --- 워크플로 기본값 --------------------------------------------------------------

def test_ci_has_permissions_and_concurrency():
    ci = CI.read_text(encoding="utf-8")
    assert re.search(r"^permissions:", ci, re.MULTILINE), "ci.yml 최상단에 permissions: 가 없다"
    assert re.search(r"^concurrency:", ci, re.MULTILINE), "ci.yml 최상단에 concurrency: 가 없다"
    assert "cancel-in-progress:" in ci


def test_every_ci_job_has_a_timeout():
    jobs = _jobs(CI.read_text(encoding="utf-8"))
    missing = [j for j, block in jobs.items() if not re.search(r"^    timeout-minutes:[ \t]*\d+", block, re.MULTILINE)]
    assert not missing, f"timeout-minutes 가 없는 잡: {missing}"


def test_ci_installs_core_only_through_pyproject():
    """잡이 core 를 따로 깔면 핀과 다른 판을 시험한다 — research 잡이 0.10.1 핀 옆에서 0.8.0 을 시험하고 있었다."""
    code = "\n".join(line for line in CI.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))
    assert "krx-quant-core" not in code
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    pin = next(d.split("==")[1] for d in extras["dependencies"] if d.startswith("krx-quant-core=="))
    assert f"krx-quant-core[portfolio]=={pin}" in extras["optional-dependencies"]["portfolio"]


def test_ci_runs_after_merges_to_both_protected_branches():
    assert re.search(r"push:\n    branches: \[main, develop\]", CI.read_text(encoding="utf-8"))


def test_locked_job_tests_the_lockfile():
    job = _jobs(CI.read_text(encoding="utf-8"))["locked"]
    assert "uv sync --locked" in job and "uv run --no-sync pytest" in job


# --- 커밋 신원 검사 ---------------------------------------------------------------

_OK = "48156556+younghwan91@users.noreply.github.com"


def _run_identity_guard(tmp_path, emails, **override):
    """워크플로의 셸을 그대로 꺼내, 첫 커밋이 origin/main 이고 뒤에 ``emails`` 커밋이 붙은 저장소에서 돌린다."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

    def git(*args, email=_OK):
        who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "t"), ("EMAIL", email))}
        return subprocess.run(["git", *args], cwd=tmp_path, env=env | who, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "base")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    for e in emails:
        git("commit", "-q", "--allow-empty", "-m", "work", email=e)
    text = IDENTITY.read_text(encoding="utf-8")
    script = textwrap.dedent(text.split("        run: |\n", 1)[1])
    assert "${{" not in script, "이벤트 값은 env 로만 넘긴다 — 셸에 직접 끼우면 브랜치 이름이 명령이 된다"
    head = git("rev-parse", "HEAD")
    event = {"EVENT_NAME": "push", "REF_TYPE": "branch", "REF_NAME": "work", "DEFAULT_BRANCH": "main", "BEFORE": "0" * 40,
             "SHA": head, "PR_BASE": "", "PR_HEAD": head,
             "ALLOWED_EMAILS": re.search(r"ALLOWED_EMAILS: \|\n((?: {12}.+\n)+)", text).group(1)}
    return subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env | event | override, capture_output=True, text=True)


def test_identity_guard_accepts_allowed_and_empty_ranges(tmp_path):
    r = _run_identity_guard(tmp_path, [])
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("before", ["0" * 40, "1" * 40], ids=["new-branch", "force-push-lost-before"])
def test_identity_guard_checks_every_unpublished_commit(tmp_path, before):
    """가장 오래된 커밋도 본다 — 최근 50개만 보던 때는 이 커밋이 검사 없이 공개됐다. 로그에 이메일은 안 찍는다."""
    r = _run_identity_guard(tmp_path, ["someone@example.com"] + [_OK] * 50, BEFORE=before)
    assert r.returncode == 1 and "허용 목록에 없다" in r.stdout
    assert "someone@example.com" not in r.stdout + r.stderr


def test_identity_guard_fails_when_the_range_cannot_be_read(tmp_path):
    """PR 의 base 커밋이 없어 git 이 범위를 못 읽으면 통과가 아니라 실패다."""
    r = _run_identity_guard(tmp_path, [_OK], EVENT_NAME="pull_request", PR_BASE="1" * 40)
    assert r.returncode != 0 and "이상 없음" not in r.stdout


def test_claude_md_imports_agents_md():
    """``@`` 가 없으면 Claude 세션은 파일 이름만 읽고 규칙을 하나도 못 받는다(#52 뒤로 그랬다)."""
    assert (REPO / "CLAUDE.md").read_text(encoding="utf-8").splitlines()[0] == "@AGENTS.md"


# --- 로컬 훅과 CI 의 일치 --------------------------------------------------------

def test_ruff_pre_commit_rev_matches_dev_pin():
    block = _pre_commit_repo("https://github.com/astral-sh/ruff-pre-commit")
    m = re.search(r"^    rev:[ \t]*[\"']?([^\s\"']+)", block, re.MULTILINE)
    assert m, "ruff-pre-commit 에 rev: 가 없다"
    assert m.group(1) == f"v{_ruff_pin()}", f"ruff-pre-commit rev {m.group(1)} ≠ pyproject 핀 v{_ruff_pin()}"


def test_ruff_hook_scope_matches_ci_lint():
    ci = CI.read_text(encoding="utf-8")
    m = re.search(r"run:[ \t]*ruff check ([^\n]+)", ci)
    assert m, "ci.yml 에 ruff check 단계가 없다"
    ci_dirs = {p.strip().rstrip("/") for p in m.group(1).split()}
    block = _pre_commit_repo("https://github.com/astral-sh/ruff-pre-commit")
    f = re.search(r"^\s+files:[ \t]*\^\(([^)]*)\)/", block, re.MULTILINE)
    assert f, "ruff 훅에 files: ^(…)/ 범위가 없다"
    assert set(f.group(1).split("|")) == ci_dirs


def test_guardrails_hook_runs_the_ci_command():
    ci = CI.read_text(encoding="utf-8")
    assert "run: python scripts/check_guardrails.py\n" in ci
    block = _pre_commit_repo("local")
    assert re.search(r"^\s+entry:[ \t]*python scripts/check_guardrails\.py[ \t]*$", block, re.MULTILINE)
    assert re.search(r"^\s+pass_filenames:[ \t]*false", block, re.MULTILINE)


def test_pre_commit_job_needs_the_base_ref():
    """가드레일 훅의 원장 비교(린트 (k))는 origin/main 이 있어야 돈다. 얕은 체크아웃이면 CI 에서 실패한다."""
    job = _jobs(CI.read_text(encoding="utf-8"))["pre-commit"]
    assert "fetch-depth: 0" in job
    assert "pre-commit run --all-files" in job


def test_typecheck_job_uses_pyproject_config():
    job = _jobs(CI.read_text(encoding="utf-8"))["typecheck"]
    assert re.search(r"^\s+run:[ \t]*mypy[ \t]*$", job, re.MULTILINE), "typecheck 잡은 인자 없이 mypy 를 돌린다(설정은 pyproject)"
    cfg = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["mypy"]
    assert cfg["files"] == ["src/swing_it"]


# mypy 면제 목록의 기준선(#18 첫 CI, 2026-12-07). 면제는 줄어들기만 한다 — 모듈을 고쳐 목록에서 빼면 여기서도 뺀다.
MYPY_IGNORE_BASELINE = frozenset({
    "swing_it.book.accounting",
    "swing_it.book.context",
    "swing_it.book.metrics",
    "swing_it.book.nulls",
    "swing_it.book.optimized",
    "swing_it.book.parity",
    "swing_it.book.seam",
    "swing_it.diagnostics.r_distribution",
    "swing_it.features.universe",
    "swing_it.news.import_legacy",
    "swing_it.news.labelset",
    "swing_it.pipeline.gate",
    "swing_it.price_adjust",
    "swing_it.validation.optimization",
})


def test_mypy_ignore_list_only_shrinks():
    cfg = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["mypy"]
    ignored: set[str] = set()
    for ov in cfg.get("overrides", []):
        if ov.get("ignore_errors"):
            mods = ov["module"]
            ignored |= {mods} if isinstance(mods, str) else set(mods)
    added = ignored - MYPY_IGNORE_BASELINE
    assert not added, f"mypy 면제 목록에 새 모듈이 들어왔다(줄어들기만 해야 한다): {sorted(added)}"
    assert not any(m.endswith("*") for m in ignored), "면제는 모듈 단위로만 — 와일드카드 금지"
