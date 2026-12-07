"""pead_reverify 바 4·5 부호 판정의 0 허용오차(정정 RV-2, REVIEW_RV2 M1).

A2 팔의 손 안 댄 창 MDD 변화가 −1.1e-16(부동소수점 잡음)이었는데 ``np.sign`` 이 −1 을 내어
탐색창(−0.0188)과 "같은 부호"로 바 5 가 충족으로 찍혔다. 잡음은 0 으로 보고 0 은 통과시키지 않는다.
DB·네트워크 불요.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXTRA_PATH = [str(REPO / "research" / "experiments"), str(REPO / "research" / "signals")]


def _load():
    sys.path[:0] = [p for p in EXTRA_PATH if p not in sys.path]
    path = REPO / "research" / "experiments" / "pead_reverify.py"
    spec = importlib.util.spec_from_file_location("_pead_reverify_bar_sign", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def _same_sign(s) -> bool:
    return bool(s[0] == s[1] and s[0] != 0)


def test_float_noise_is_zero_and_does_not_pass_bar():
    m = _load()
    noisy = [-0.0188, -1.1102e-16]  # A2 explore / held_out (RESULTS_A2.json)
    assert _same_sign(np.sign(noisy))  # 고치기 전 판정: 잡음이 "충족"을 만든다
    assert not _same_sign(m.tol_sign(noisy))
    assert list(m.tol_sign([1.11e-16, 2.22e-16, 0.0])) == [0.0, 0.0, 0.0]


def test_real_values_keep_sign():
    m = _load()
    assert list(m.tol_sign([-0.0188, 0.0096, 1e-6])) == [-1.0, 1.0, 1.0]
    assert _same_sign(m.tol_sign([-0.0188, -0.002]))
