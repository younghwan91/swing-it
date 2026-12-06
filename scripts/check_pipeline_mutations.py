#!/usr/bin/env python
"""파이프라인 가드의 변이 시험 — 가드를 없앴을 때 선언한 시험이 정말 빨개지는가.

통과만 보는 시험은 규칙이 죽어도 초록이다(GUARDRAILS §4.5). ``tests/pipeline_mutations.toml`` 의 변이를 하나씩 소스에 넣고,
선언한 시험이 실패하는지 본다. 앵커가 없으면 경고가 아니라 실패다 — 돌지 않은 변이는 아무것도 증명하지 않는다.

변이는 임시 사본에만 쓴다. 작업 트리에 쓰고 ``finally`` 로 되돌리면 SIGKILL·OOM 에 가드를 지운 소스와 변이된 원장이 남고,
운영 체크아웃(quant-airflow 가 라이브 마운트)에서는 그 사이 DAG 가 가드 없는 ``storage`` 를 import 한다.

    [[mutation]]
    id = "짧은-이름"
    why = "이 가드가 없으면 무슨 일이 생기는가"
    guards = ["tests/test_x.py::test_y"]
    file = "src/x.py"
    find = "정확히 한 번 나오는 문자열"
    replace = "바꿀 문자열"

실행: ``python scripts/check_pipeline_mutations.py`` (CI 단계, 약 1분). exit 0 = 전부 잡힘.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parent.parent
SPEC = "tests/pipeline_mutations.toml"
#: git 저장소가 아닌 루트를 통째로 복사할 때 뺀다.
_NOT_COPIED = shutil.ignore_patterns(".git", ".venv", "data", "__pycache__", "node_modules",
                                     ".pytest_cache", ".mypy_cache", ".ruff_cache")


def _pytest(root: Path, guards: list[str], python: str) -> int:
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([python, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *guards],
                          cwd=root, env=env, capture_output=True, text=True, timeout=600).returncode


def _git(root: Path, *args: str) -> "str | None":
    """``root`` 에서 git 을 부른 표준 출력. git 이 없거나 실패하면 ``None``."""
    try:
        r = subprocess.run(("git", *args), cwd=root, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _share_history(root: Path, work: Path, gitdir: Path) -> None:
    """사본이 원본 저장소의 커밋·참조를 읽게 한다 — 린트 (k)·면제 목록 시험이 ``origin/main`` 을 ``git show`` 한다.

    연결 작업 트리와 같은 모양이다: 사본의 ``.git`` 파일이 사본 전용 ``gitdir`` 을 가리키고, 그 ``commondir`` 이 원본의 공유
    저장소(객체·참조)다. ``HEAD``·인덱스는 원본의 복사본이라 사본 안의 ``git status`` 는 원본과 같은 답을 내면서도 원본
    작업 트리의 상태를 건드리지 않는다. ``git worktree add`` 는 원본 저장소에 작업 트리 기록을 남기고, 죽으면 그 기록이 남는다.
    ``git clone --local`` 은 ``refs/remotes/origin/*`` 를 가져오지 않는다. ``GIT_DIR`` 환경변수는 시험이 임시 폴더에서 부르는
    ``git init`` 까지 원본으로 돌린다.
    """
    common = _git(root, "rev-parse", "--git-common-dir")
    head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD")
    index = _git(root, "rev-parse", "--git-path", "index")
    if common is None or head is None:
        return
    gitdir.mkdir()
    (gitdir / "commondir").write_text(f"{_from(root, common).resolve()}\n", encoding="utf-8")
    (gitdir / "HEAD").write_text(f"{head.strip()}\n", encoding="utf-8")
    if index is not None and _from(root, index).is_file():
        shutil.copyfile(_from(root, index), gitdir / "index")
    (work / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")


def _from(root: Path, out: str) -> Path:
    """``git rev-parse`` 가 낸 경로(상대면 ``root`` 기준)."""
    p = Path(out.strip())
    return p if p.is_absolute() else root / p


@contextmanager
def _scratch_copy(root: Path) -> Iterator[Path]:
    """``root`` 의 지금 내용(커밋 안 한 수정 포함)을 임시 폴더에 복사해 그 경로를 내준다. 끝나면 지운다.

    git 저장소면 추적 파일과 무시되지 않은 새 파일만 복사한다(``.env``·``data/``·``.venv`` 같은 무시 파일은 CI 체크아웃에도
    없다). 지운 추적 파일은 작업 트리처럼 사본에도 없다. git 저장소가 아니면 통째로 복사한다.
    """
    root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="pipeline-mutations-") as tmp:
        work = Path(tmp) / "repo"
        top = _git(root, "rev-parse", "--show-toplevel")
        if top is not None and Path(top.strip()).resolve() == root:
            listed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
            if listed is None:
                raise RuntimeError(f"{root} 의 파일 목록을 git 에서 읽지 못했다")
            work.mkdir()
            for rel in sorted(set(filter(None, listed.split("\0")))):
                src = root / rel
                if not (src.is_symlink() or src.is_file()):
                    continue
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst, follow_symlinks=False)
            _share_history(root, work, Path(tmp) / "gitdir")
        else:
            shutil.copytree(root, work, symlinks=True, ignore=_NOT_COPIED)
        yield work


def run_mutations(root: Path, spec: Path, *, python: str = sys.executable, say=print) -> int:
    """변이를 전부 돌리고 실패 수를 돌려준다. 선언 오류·돌지 않은 변이도 실패로 센다.

    ``root`` 는 읽기만 한다 — 시험과 변이는 :func:`_scratch_copy` 사본에서 돈다.
    """
    mutations = tomllib.loads(spec.read_text(encoding="utf-8")).get("mutation", [])
    if not mutations:
        say(f"{spec} 에 [[mutation]] 이 없다")
        return 1
    with _scratch_copy(root) as work:
        return _run_in(work, mutations, python, say)


def _run_in(work: Path, mutations: list[dict], python: str, say) -> int:
    guards = sorted({g for m in mutations for g in m.get("guards", [])})
    if _pytest(work, guards, python) != 0:
        say("변이 전에 시험이 이미 빨갛다 — 늘 빨간 시험은 아무것도 증명하지 않는다")
        return 1
    bad = 0
    for m in mutations:
        mid = m.get("id", "?")
        if not m.get("guards") or not m.get("file") or "find" not in m or "replace" not in m:
            say(f"[{mid}] 선언 오류: guards·file·find·replace 가 필요하다")
            bad += 1
            continue
        target = work / m["file"]
        if not target.is_file():
            say(f"[{mid}] 파일이 없다: {m['file']}")
            bad += 1
            continue
        original = target.read_bytes()
        text = original.decode("utf-8")
        count = text.count(m["find"])
        if count != 1:
            say(f"[{mid}] 앵커가 {m['file']} 에서 {count}번 나온다 — 정확히 1번이어야 한다")
            bad += 1
            continue
        try:
            target.write_bytes(text.replace(m["find"], m["replace"]).encode("utf-8"))
            code = _pytest(work, m["guards"], python)
        finally:
            target.write_bytes(original)        # 사본 안에서 되돌린다 — 다음 변이는 원본 바이트에서 시작한다
        if code == 1:
            say(f"[{mid}] 잡힘")
        else:
            why = "시험이 초록이다 — 이 가드를 못 지킨다" if code == 0 else f"시험이 실패가 아니라 오류로 끝났다(pytest {code})"
            say(f"[{mid}] {why}: {m.get('why', '')}")
            bad += 1
    say(f"변이 {len(mutations)}개, 못 잡음·오류 {bad}개")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", type=Path, default=REPO / SPEC)
    args = ap.parse_args()
    return 1 if run_mutations(REPO, args.spec) else 0


if __name__ == "__main__":
    sys.exit(main())
