"""덧붙이기 전용 JSONL 파일의 마지막 줄 다루기 — 표준 라이브러리만 쓴다."""

from __future__ import annotations

import os
from pathlib import Path


def end_last_line(path: Path) -> None:
    """파일이 개행으로 끝나지 않으면 개행 하나를 붙인다. 없거나 빈 파일이면 아무것도 하지 않는다.

    쓰다 죽었거나 편집기가 마지막 개행을 지운 파일에 그대로 덧붙이면, 멀쩡한 새 줄까지 앞 줄에 붙어 둘 다 못 읽는다.

    Args:
        path: 덧붙이기 직전의 JSONL 파일.
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")
