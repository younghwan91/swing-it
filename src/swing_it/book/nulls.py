"""9단계 널 — 신호를 종목끼리 섞은 같은 메뉴의 무작위 신호. 합격 바는 러너가 사전등록한다. 4단계 IC 널은 :func:`swing_it.validation.ic.ic_permutation_null`.

**π 는 신호의 베타·변동성·사이즈 상관을 지운다.** 알파 0 이어도 기울기가 있는 신호는 이 널을 그냥 넘는다(기울기 입력에서 95 백분위 기각률 23~28%, 검증 4단계).
이 널만으로 알파를 주장하지 않는다. 팩터 회귀(:func:`swing_it.diagnostics.hac.ols_hac`)와 함께 쓴다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from swing_it.book.accounting import check_invariants, simulate
from swing_it.book.context import Ctx
from swing_it.book.metrics import ANN_20, ir, oos, step_returns
from swing_it.book.pool import fork_pool
from swing_it.book.spec import DEFAULT_SPEC, BookSpec, Cell, Flags
from swing_it.validation.keys import keyed_rng

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

N_PERM = 300
N_BOOT, BOOT_MEAN_BLOCK = 10_000, 3


@dataclass(frozen=True)
class _PermJob:
    """널 작업자가 공유하는 입력.

    Attributes:
        ctx: 패널 묶음.
        cell: 최적화 설정 칸.
        ic_by_year: 연도 → IC.
        sigma_r: 격자일 → R 사전 능동위험.
        window: 평가 구간.
        spec: 북 규칙.
        flags: 규칙 스위치.
        ann: 스텝 연환산 배수.
    """

    ctx: Ctx
    cell: Cell
    ic_by_year: dict
    sigma_r: dict
    window: tuple[str, str]
    spec: BookSpec
    flags: Flags
    ann: float


_JOB: "_PermJob | None" = None


def _set_job(job: "_PermJob | None") -> None:
    """작업자 초기화. 부모에서는 부르지 않는다.

    Args:
        job: 작업자 전역에 놓을 공유 입력.
    """
    global _JOB
    _JOB = job


def stationary_boot_dir(aO: ArrayLike, aR: ArrayLike, n: int = N_BOOT, mean_block: float = BOOT_MEAN_BLOCK,
                        seed_key: str = "boot-dIR", ann: float = ANN_20) -> np.ndarray:
    """ΔIR 의 정상(stationary) 블록 부트스트랩 분포(보고만).

    Args:
        aO: O 북 스텝 초과수익열.
        aR: R 북 스텝 초과수익열(같은 스텝).
        n: 부트스트랩 반복 수.
        mean_block: 평균 블록 길이(스텝).
        seed_key: ``keyed_rng`` 시드 이름.
        ann: 스텝 연환산 배수.

    Returns:
        길이 ``n`` 의 IR(O) − IR(R) 표본.

    Raises:
        ValueError: 두 열의 길이가 다르거나, 비었거나, NaN·inf 가 있을 때.
    """
    aO, aR = np.asarray(aO, dtype=np.float64), np.asarray(aR, dtype=np.float64)
    if aO.size != aR.size:
        raise ValueError(f"두 수익열의 길이가 다르다: {aO.size}·{aR.size} — 같은 스텝끼리 비교해야 한다")
    if aO.size == 0:
        raise ValueError("수익열이 비었다")
    if not (np.isfinite(aO).all() and np.isfinite(aR).all()):
        raise ValueError("수익열에 NaN·inf 가 있다 — ir 이 조용히 빼면 두 열의 표본이 달라진다")
    rng = keyed_rng(seed_key)
    T = len(aO)
    p = 1.0 / mean_block
    out = np.empty(n)
    for b in range(n):
        idx = np.empty(T, dtype=int)
        i = rng.integers(T)
        for s in range(T):
            if s and rng.random() < p:
                i = rng.integers(T)
            idx[s] = i
            i = (i + 1) % T
        out[b] = ir(aO[idx], ann) - ir(aR[idx], ann)
    return out


class _RowPermuted:
    """``sig[pi]`` 의 읽기 전용 보기 — ``view[rows, t]`` 만 받는다. 스텝마다 그 칸만 읽으니 작업마다 패널을 통째로 복사하지 않는다.

    Args:
        sig: 진짜 신호 패널 ``code × date``.
        pi: 행 순열.

    Attributes:
        sig: 진짜 신호 패널.
        pi: 행 순열.
    """

    __slots__ = ("sig", "pi")

    def __init__(self, sig: np.ndarray, pi: np.ndarray) -> None:
        self.sig, self.pi = sig, pi

    def __getitem__(self, key: tuple[Any, int]) -> np.ndarray:
        """``sig[pi[rows], t]``.

        Args:
            key: ``(rows, t)`` — 행 번호(배열·슬라이스)와 열 번호.

        Returns:
            순열한 행의 t 열 값.
        """
        rows, t = key
        return self.sig[self.pi[rows], t]


def _perm_task(a: tuple[int, str]) -> tuple[int, str, float, float, list[str]]:
    """널 작업 하나 — 순열 r 로 한 북을 돌려 평가 구간 2배 IR 과 불변식 위반을 낸다(작업자 전역 ``_JOB`` 을 읽는다).

    Args:
        a: ``(순열 번호 r, 북 종류 "R"·"O")``.

    Returns:
        ``(r, kind, 2배 IR, 순열 NaN 비율(O 만, R 은 NaN), 위반 문장 목록)``.
    """
    r, kind = a
    job = _JOB
    ctx, cell, spec, flags = job.ctx, job.cell, job.spec, job.flags
    pi = keyed_rng("perm", r).permutation(ctx.sig.shape[0])
    recs = simulate(ctx, kind, cell, flags, rank_sig=_RowPermuted(ctx.sig, pi), ic_by_year=job.ic_by_year, sigma_r=job.sigma_r, spec=spec)
    nan_share = float(np.nanmean([x.perm_nan_share for x in recs])) if kind == "O" else float("nan")
    viol = check_invariants(recs, kind, cell, spec=spec, costs=flags.costs)
    return r, kind, ir(oos(step_returns(recs, 2.0), job.window)["a"], job.ann), nan_share, viol


def permutation_nulls(ctx: Ctx, cell: Cell | None, ic_by_year: Mapping[int, float] | None,
                      sigma_r: Mapping[int, float] | None, workers: int, n: int = N_PERM, *, window: tuple[str, str],
                      spec: BookSpec = DEFAULT_SPEC, kinds: tuple[str, ...] = ("R", "O"), flags: Flags = Flags(),
                      ann: float = ANN_20) -> dict[str, Any]:
    """같은 메뉴의 무작위 신호 널. 같은 π 를 두 북에 쓴다(시드 ``keyed_rng("perm", r)``). 평가 구간 2배 IR 분포를 돌려준다.

    ``ann`` 은 스텝 연환산이다 — 간격이 20일이 아니면 러너의 값을 넘긴다. 평가 구간에 격자일이 없으면 ``ValueError``.

    Args:
        ctx: 패널 묶음. 포크 전에 격자일 변동성 캐시를 채운다.
        cell: 최적화 설정 칸(O 에 필요, R 만 돌리면 ``None`` 가능).
        ic_by_year: 연도 → IC(O 에 필요).
        sigma_r: 격자일 → R 사전 능동위험(O 에 필요).
        workers: 포크 작업자 수.
        n: 순열 수.
        window: 평가 구간 ``(시작, 끝)``.
        spec: 북 규칙.
        kinds: 돌릴 북 종류.
        flags: 규칙 스위치.
        ann: 스텝 연환산 배수.

    Returns:
        ``"R"``·``"O"``: 순열별 2배 IR 배열(안 돌린 종류는 NaN), ``"O_perm_nan_share"``: 순열별 NaN 비율,
        ``"violations"``: ``perm<r>`` 를 붙인 불변식 위반 문장 목록.

    Raises:
        ValueError: 평가 구간에 격자일이 없을 때.
    """
    in_window = [window[0] <= str(ctx.dates[t].date()) <= window[1] for t in ctx.grid]
    if not any(in_window):
        raise ValueError(f"평가 창 {window} 에 격자일이 없다 — 널이 전부 NaN 이 된다")
    job = _PermJob(ctx, cell, ic_by_year, sigma_r, window, spec, flags, ann)
    for t in ctx.grid:      # 포크 전에 채워 작업자들이 같은 값을 공유한다
        ctx.vol(t)
    tasks = [(r, k) for r in range(n) for k in kinds]
    with fork_pool(workers, _set_job, (job,)) as pool:
        res = list(pool.imap_unordered(_perm_task, tasks, chunksize=1))
    out = {"R": np.full(n, np.nan), "O": np.full(n, np.nan), "O_perm_nan_share": np.full(n, np.nan), "violations": []}
    for r, kind, v, s, viol in res:
        out[kind][r] = v
        out["violations"] += [f"perm{r} {x}" for x in viol]
        if kind == "O":
            out["O_perm_nan_share"][r] = s
    return out
