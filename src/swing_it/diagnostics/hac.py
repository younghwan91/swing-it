"""OLS + Newey-West — 팩터 회귀 알파의 HAC t, 스텝 수익의 HAC t. numpy 만 쓴다."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

NW_LAG = 2


def too_few_rows(n: int, p: int, lag: int) -> bool:
    """``ols_hac`` 가 회귀를 건너뛰고 NaN 을 돌려주는 조건. ``p`` 는 상수 포함 열 수다."""
    return n < p + lag + 2


def ols_hac(y: ArrayLike, X: ArrayLike, lag: int = NW_LAG) -> dict[str, Any]:
    """OLS + Newey-West(Bartlett, ``lag``) 샌드위치. 자유도 보정 없음 — 상수만이면 core ``newey_west_t`` 와 같다.

    ``X`` 는 상수 열을 포함하지 않는다(여기서 붙인다). 유한하지 않은 행은 뺀다.

    Args:
        y: 종속 변수(길이 n).
        X: 설명 변수(n 행, 1차원이면 한 열). 상수 열은 넣지 않는다.
        lag: Newey-West 지연 수.

    Returns:
        ``{"n", "alpha", "t_alpha", "beta", "t_beta", "r2"}``. 유한한 행이 ``열 수 + 1 + lag + 2`` 개보다 적으면
        n 외의 값은 NaN 이다. se=0 인 계수의 t 는 NaN.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64).reshape(len(y), -1)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    Z = np.column_stack([np.ones(len(y)), X])
    n, p = Z.shape
    if too_few_rows(n, p, lag):
        return {"n": int(n), "alpha": float("nan"), "t_alpha": float("nan"), "beta": [float("nan")] * (p - 1),
                "t_beta": [float("nan")] * (p - 1), "r2": float("nan")}
    ZtZi = np.linalg.pinv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    e = y - Z @ b
    u = Z * e[:, None]
    S = u.T @ u
    for k in range(1, lag + 1):
        G = u[k:].T @ u[:-k]
        S += (1.0 - k / (lag + 1.0)) * (G + G.T)
    V = ZtZi @ S @ ZtZi
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    ss = float(((y - y.mean()) ** 2).sum())
    return {"n": int(n), "alpha": float(b[0]), "t_alpha": float(t[0]), "beta": [float(v) for v in b[1:]],
            "t_beta": [float(v) for v in t[1:]], "r2": float(1.0 - (e @ e) / ss) if ss > 0 else float("nan")}


def nw_t_rows(X: np.ndarray, lag: int = NW_LAG) -> np.ndarray:
    """행마다 core ``newey_west_t`` 의 t(평균/HAC se). se=0 이거나 관측이 ``lag`` + 2 보다 적으면 NaN.

    core 와 달리 NaN 을 빼지 않는다 — 비유한 값이 있는 행은 NaN 이 된다.

    Args:
        X: 행 = 계열, 열 = 시점인 2차원 배열.
        lag: Newey-West 지연 수.

    Returns:
        행별 t 값 배열.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[1]
    if n < lag + 2:
        return np.full(X.shape[0], np.nan)
    mu = X.mean(axis=1)
    d = X - mu[:, None]
    var = (d * d).sum(axis=1) / n
    for k in range(1, lag + 1):
        var += 2.0 * (1.0 - k / (lag + 1.0)) * (d[:, k:] * d[:, :-k]).sum(axis=1) / n
    se = np.sqrt(np.clip(var, 0.0, None) / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, mu / se, np.nan)
