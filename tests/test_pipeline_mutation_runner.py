"""변이 시험 도구 자신의 시험 — 못 잡는 변이·돌지 않은 변이를 정말 실패로 내는가."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

_SOURCE = "def f(x):\n    return x + 1\n"
_TEST = "import m\n\ndef test_f():\n    assert m.f(1) == 2\n\ndef test_blind():\n    assert True\n"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("check_pipeline_mutations", REPO / "scripts" / "check_pipeline_mutations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project(tmp_path: Path, mutation: str) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "m.py").write_text(_SOURCE, encoding="utf-8")
    (tmp_path / "tests" / "test_m.py").write_text(_TEST, encoding="utf-8")
    spec = tmp_path / "muts.toml"
    spec.write_text(mutation, encoding="utf-8")
    return spec


_CAUGHT = '''
[[mutation]]
id = "off-by-one"
guards = ["tests/test_m.py::test_f"]
file = "src/m.py"
find = "x + 1"
replace = "x + 2"
'''


def test_caught_mutation_passes_and_source_is_restored(runner, tmp_path):
    spec = _project(tmp_path, _CAUGHT)
    assert runner.run_mutations(tmp_path, spec, say=lambda _: None) == 0
    assert (tmp_path / "src" / "m.py").read_text(encoding="utf-8") == _SOURCE


def test_blind_guard_is_a_failure(runner, tmp_path):
    spec = _project(tmp_path, _CAUGHT.replace("test_f", "test_blind"))
    assert runner.run_mutations(tmp_path, spec, say=lambda _: None) == 1
    assert (tmp_path / "src" / "m.py").read_text(encoding="utf-8") == _SOURCE


@pytest.mark.parametrize("old,new", [
    ('find = "x + 1"', 'find = "not there"'),          # 앵커 없음 — 돌지 않은 변이는 실패다
    ('find = "x + 1"', 'find = "x"'),                  # 앵커가 여러 번
    ('file = "src/m.py"', 'file = "src/gone.py"'),     # 파일 없음
    ('guards = ["tests/test_m.py::test_f"]\n', ""),    # 선언 오류
])
def test_unrun_mutation_is_a_failure_not_a_warning(runner, tmp_path, old, new):
    spec = _project(tmp_path, _CAUGHT.replace(old, new))
    assert runner.run_mutations(tmp_path, spec, say=lambda _: None) >= 1


def test_syntax_error_mutation_does_not_count_as_caught(runner, tmp_path):
    """수집 오류로 빨개진 것을 잡힌 것으로 치면 아무 변이나 통과한다."""
    spec = _project(tmp_path, _CAUGHT.replace('replace = "x + 2"', 'replace = "x +"'))
    assert runner.run_mutations(tmp_path, spec, say=lambda _: None) == 1


def test_empty_spec_is_a_failure(runner, tmp_path):
    assert runner.run_mutations(tmp_path, _project(tmp_path, ""), say=lambda _: None) == 1


def test_red_baseline_is_a_failure(runner, tmp_path):
    """늘 빨간 시험은 아무것도 증명하지 않는다."""
    spec = _project(tmp_path, _CAUGHT)
    (tmp_path / "tests" / "test_m.py").write_text("def test_f():\n    assert False\n", encoding="utf-8")
    assert runner.run_mutations(tmp_path, spec, say=lambda _: None) == 1


def test_every_declared_mutation_targets_a_real_anchor(runner):
    """앵커가 썩으면 CI 단계에서 실패하지만, 여기서 먼저 빠르게 본다."""
    import tomllib

    for spec in (runner.SPEC, "tests/pipeline_mutations_core.toml"):
        for m in tomllib.loads((REPO / spec).read_text(encoding="utf-8"))["mutation"]:
            assert (REPO / m["file"]).read_text(encoding="utf-8").count(m["find"]) == 1, m["id"]


# --- 사본에서 돈다(M5) — 작업 트리에 쓰고 finally 로 되돌리면 SIGKILL·OOM 에 변이본이 남는다 -----------------

def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_crash_mid_mutation_leaves_the_original_untouched(runner, tmp_path, monkeypatch):
    """변이를 넣고 시험을 돌리는 도중 터져도 원본 바이트는 그대로고 사본은 지워진다."""
    spec = _project(tmp_path, _CAUGHT)
    before = _files(tmp_path)
    seen = []

    def crash(root, guards, python):
        seen.append(root)
        if len(seen) == 1:
            return 0                                                    # 변이 전 기준선
        assert root != tmp_path and (root / "src" / "m.py").read_text(encoding="utf-8") == _SOURCE.replace("x + 1", "x + 2")
        assert _files(tmp_path) == before, "변이가 원본에 들어갔다"
        raise RuntimeError("변이 도중 중단")

    monkeypatch.setattr(runner, "_pytest", crash)
    with pytest.raises(RuntimeError, match="변이 도중 중단"):
        runner.run_mutations(tmp_path, spec, say=lambda _: None)
    assert len(seen) == 2
    assert _files(tmp_path) == before
    assert not seen[0].exists(), "사본이 남았다"


def test_the_copy_of_a_git_repo_sees_its_history_and_uncommitted_edits(runner, tmp_path, monkeypatch):
    """린트 (k)·면제 목록 시험은 사본에서 origin/main 을 git show 한다. 커밋 안 한 수정과 새 파일은 사본에 있고,
    무시 파일(.env 등)은 없다. 원본 저장소에 작업 트리 기록을 남기지 않는다."""
    repo = tmp_path / "repo"
    repo.mkdir()
    spec = _project(repo, _CAUGHT)
    (repo / ".gitignore").write_text("secret.env\n", encoding="utf-8")

    def git(*args, cwd=repo):
        return subprocess.run(("git", *args), cwd=cwd, capture_output=True, text=True, check=True,
                              env={**os.environ, "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}).stdout.rstrip("\n")
    # rstrip only: strip() would eat the leading space of the porcelain XY column (" M src/m.py").

    git("init", "-q")
    git("config", "core.hooksPath", "")
    git("config", "user.name", "t")
    git("config", "user.email", "t@example.com")
    git("add", "-A")
    git("commit", "-qm", "base", "--no-verify")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    (repo / "secret.env").write_text("KEY=1\n", encoding="utf-8")
    (repo / "tests" / "test_new.py").write_text("def test_new():\n    assert True\n", encoding="utf-8")
    (repo / "src" / "m.py").write_text(_SOURCE + "# uncommitted\n", encoding="utf-8")
    before = _files(repo / ".git")
    seen = {}

    def look(root, guards, python):
        if not seen:
            seen.update(root=root, files=sorted(p for p in _files(root) if p != ".git"),
                        m=(root / "src" / "m.py").read_text(encoding="utf-8"),
                        top=git("rev-parse", "--show-toplevel", cwd=root),
                        origin=git("rev-parse", "origin/main", cwd=root),
                        status=git("status", "--porcelain", cwd=root))
            return 0
        return 1

    monkeypatch.setattr(runner, "_pytest", look)
    assert runner.run_mutations(repo, spec, say=lambda _: None) == 0
    assert seen["files"] == [".gitignore", "muts.toml", "src/m.py", "tests/test_m.py", "tests/test_new.py"]
    assert seen["m"].endswith("# uncommitted\n")
    assert Path(seen["top"]).resolve() == seen["root"].resolve()
    assert seen["origin"] == git("rev-parse", "HEAD")
    assert seen["status"].splitlines() == [" M src/m.py", "?? tests/test_new.py"]
    assert not seen["root"].exists()
    assert len(git("worktree", "list").splitlines()) == 1
    assert _files(repo / ".git") == before, "원본 저장소가 바뀌었다"
