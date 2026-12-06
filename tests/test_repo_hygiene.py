"""공개 레포 위생 — 비밀·로컬 산출물이 무시되는지, 직접 쓰는 의존성이 선언돼 있는지 본다 (#28).

origin 은 PUBLIC 이다. ``.gitignore`` 규칙이 빠지면 ``.env.local``·개인 설정·피클 캐시가 ``git add`` 한 번에 올라간다.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

MUST_IGNORE = (
    ".env",
    ".env.local",
    ".env.production",
    ".claude/settings.local.json",
    "graphify-out/graph.json",
    "cache/riskmodel.pkl",
)
MUST_TRACK = (".env.example", ".claude/settings.json")


def _ignored(paths: tuple[str, ...]) -> set[str]:
    """``git check-ignore`` 가 무시한다고 답한 경로. 경로가 실제로 없어도 규칙만으로 판정한다."""
    out = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    # 0 = 하나 이상 무시, 1 = 아무것도 무시 안 함, 그 밖은 오류
    assert out.returncode in (0, 1), out.stderr
    return set(out.stdout.split())


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="git 작업 트리가 아니다")
def test_secrets_and_local_artifacts_are_ignored():
    ignored = _ignored(MUST_IGNORE)
    missing = [p for p in MUST_IGNORE if p not in ignored]
    assert not missing, f".gitignore 가 무시하지 않는다: {missing}"


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="git 작업 트리가 아니다")
def test_shared_templates_stay_tracked():
    ignored = _ignored(MUST_TRACK)
    assert not ignored, f".gitignore 가 추적해야 할 파일까지 무시한다: {sorted(ignored)}"


def _names(specs: list[str]) -> set[str]:
    return {re.split(r"[<>=!~\[; ]", s, maxsplit=1)[0].strip().lower() for s in specs}


def test_direct_imports_are_declared():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    # src 가 직접 import 하는 numpy 는 기본 의존성이어야 한다(pandas 경유 설치에 기대지 않는다).
    assert "numpy" in _names(project["dependencies"])
    # optuna 는 지연 import 하는 선택 의존성 — 어느 extra 에든 있어야 깨끗한 환경에서 BO 경로를 재현한다.
    extras = project["optional-dependencies"]
    assert any("optuna" in _names(specs) for specs in extras.values()), "optuna 를 선언한 extra 가 없다"
