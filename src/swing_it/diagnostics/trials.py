"""다중검정 원장 — 한 알파에 **실제로 시도한 config 수**를 세는 장치.

구현(지문·중복 제거·손상 줄 무시·append-only JSONL)은 ``krx_quant_core.stats.trials``
에 있다. 코어는 설치된 패키지라 원장 위치를 추정할 수 없어 ``logs_dir`` 을 필수로
받는다. 이 모듈은 swing-it 의 기본 위치 ``research/logs`` 만 채워 넘기는 얇은 래퍼라,
``prop_gate(config=...)`` 등 기존 호출부는 바뀌지 않는다.

Deflated Sharpe / t-haircut(``gate_report``)의 시행 수 ``N`` 을 사람이 손으로 적으면
규율이 아니라 부탁이 된다(GUARDRAILS §4 공백 5). 게이트가 config 를 원장에 적고 N 은
원장에서 **읽는다**. 원장 위치: ``research/logs/<label>/TRIALS.jsonl``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, cast

import numpy as np
from krx_quant_core.stats import trials as _core
from krx_quant_core.stats.trials import LEDGER_NAME, config_fingerprint

from swing_it._jsonl import end_last_line

__all__ = [
    "LEDGER_NAME",
    "config_fingerprint",
    "count_trials",
    "ledger_path",
    "plain_config",
    "read_trials",
    "record_trial",
]


def _repo_root() -> Path:
    """이 패키지가 든 레포의 루트.

    Returns:
        ``src/swing_it/diagnostics/trials.py`` 에서 세 단계 위 폴더.
    """
    return Path(__file__).resolve().parents[3]


def _logs_dir(logs_dir: "Path | str | None") -> Path:
    """명시한 원장 폴더, 없으면 ``<레포>/research/logs``.

    Args:
        logs_dir: 원장 폴더. ``None`` 이면 기본 위치.

    Returns:
        원장 폴더 경로.
    """
    # 호출 시점에 _repo_root 를 찾는다 — 테스트가 monkeypatch 로 바꿀 수 있어야 한다.
    return Path(logs_dir) if logs_dir is not None else _repo_root() / "research" / "logs"


def plain_config(value: Any) -> Any:
    """config 의 numpy 스칼라·배열을 파이썬 값으로 바꾼다(dict·list·tuple 안까지).

    코어의 지문은 모르는 값을 ``str()`` 로 적는다. 긴 배열은 ``...`` 로 줄어 서로 다른 두 config 가 한 시행이 되고,
    ``np.int64(5)`` 와 ``5`` 는 두 시행이 된다.

    Args:
        value: config 또는 그 안의 값.

    Returns:
        같은 모양의 파이썬 값. numpy 가 아닌 값은 그대로.
    """
    if isinstance(value, dict):
        return {k: plain_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_config(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return plain_config(value.tolist()) if isinstance(value, np.ndarray) else value


def ledger_path(label: str, *, logs_dir: "Path | str | None" = None) -> Path:
    """``research/logs/<label>/TRIALS.jsonl`` 경로 (파일이 없어도 경로만 반환).

    Args:
        label: 알파 라벨.
        logs_dir: 원장 폴더. ``None`` 이면 ``research/logs``.

    Returns:
        원장 파일 경로.
    """
    return _core.ledger_path(label, logs_dir=_logs_dir(logs_dir))


def record_trial(label: str, config: dict[str, Any], *, note: str | None = None,
                 logs_dir: "Path | str | None" = None) -> str:
    """config 를 원장에 append 하고 지문을 반환. 같은 지문이 이미 있으면 다시 안 적는다.

    Args:
        label: 알파 라벨.
        config: 시도한 config.
        note: 함께 적을 메모.
        logs_dir: 원장 폴더. ``None`` 이면 ``research/logs``.

    Returns:
        config 지문.
    """
    end_last_line(ledger_path(label, logs_dir=logs_dir))
    return _core.record_trial(label, plain_config(config), note=note, logs_dir=_logs_dir(logs_dir))


def count_trials(label: str, *, logs_dir: "Path | str | None" = None) -> int:
    """이 알파에 기록된 **서로 다른** config 수. 원장이 없으면 0.

    Args:
        label: 알파 라벨.
        logs_dir: 원장 폴더. ``None`` 이면 ``research/logs``.

    Returns:
        서로 다른 config 수. 못 읽는 줄은 세지 못하므로 ``RuntimeWarning`` 으로 알린다 — N 이 작으면 보정이 약해진다.
    """
    path = ledger_path(label, logs_dir=logs_dir)
    if path.exists():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        lost = len(lines) - len(_core.read_trials(label, logs_dir=_logs_dir(logs_dir)))
        if lost:
            warnings.warn(f"{path}: 못 읽는 줄 {lost}개 — 시행 수가 실제보다 작다", RuntimeWarning, stacklevel=2)
    return _core.count_trials(label, logs_dir=_logs_dir(logs_dir))


def read_trials(label: str, *, logs_dir: "Path | str | None" = None) -> list[dict[str, Any]]:
    """원장 전체를 순서대로 반환(사람이 읽거나 문서에 싣기 위한 것).

    Args:
        label: 알파 라벨.
        logs_dir: 원장 폴더. ``None`` 이면 ``research/logs``.

    Returns:
        원장 줄들(순서대로).
    """
    return cast("list[dict[str, Any]]", _core.read_trials(label, logs_dir=_logs_dir(logs_dir)))
