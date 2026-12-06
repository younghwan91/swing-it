"""7단계(순위 북) — 트랜치를 신호 순위로 짜고, 활성 트랜치를 동일가중한다. 최적화기를 쓰지 않는다."""

from __future__ import annotations

from typing import Any

import numpy as np

from swing_it.book.context import Ctx, delisted
from swing_it.book.spec import DEFAULT_SPEC, BookSpec, Flags
from swing_it.features.universe import rank_band_eligible


def tranche_names(t: int, rank_sig: Any, sig: np.ndarray, adv: np.ndarray, cap: np.ndarray, in_u: np.ndarray,
                  top_n: int = DEFAULT_SPEC.top_n, min_names: int = DEFAULT_SPEC.min_names, *,
                  adv_floor: float = DEFAULT_SPEC.adv_floor, cap_rank: tuple[int, int] = DEFAULT_SPEC.cap_rank,
                  min_after_nan: bool = False) -> np.ndarray | None:
    """트랜치 = eligible(t) 의 신호 상위 ``top_n`` (core ``staggered_tranche_backtest.book`` 과 같은 정렬).

    ``rank_sig`` 는 순위에 쓰는 신호(진짜 또는 순열), 적격은 진짜 신호 ``sig`` 로 정한다(널에서 신호만 섞는다). 순열 값이 NaN 인 적격 종목은 고르지 않는다.

    ``min_after_nan`` 은 NaN 을 뺀 뒤 ``min_names`` 를 다시 본다. 널에서 고를 종목이 몇 개 안 남은 트랜치를 없애는 쪽이 옳지만 B 의 R 널 숫자가 바뀌어 기본은 끔이다(재현). 새 연구는 켠다(``BookSpec.min_names_after_nan``).

    Args:
        t: 결정일 열 번호.
        rank_sig: 순위에 쓰는 ``code × date`` 신호. ``rank_sig[rows, t]`` 로만 읽는다 — 배열 또는 행 순열 보기(널).
        sig: 진짜 신호 패널(적격 판정용).
        adv: t 제외 20일 평균 거래대금 패널(백만원).
        cap: 시총 패널.
        in_u: 결정일 위험모델 유니버스 U_t 불리언(길이 = 종목 수).
        top_n: 트랜치 종목 수.
        min_names: 적격이 이보다 적으면 트랜치가 없다.
        adv_floor: 거래대금 하한(백만원).
        cap_rank: 시총 순위 밴드 ``(위, 아래)``.
        min_after_nan: 순위 신호 NaN 을 뺀 뒤 ``min_names`` 를 다시 볼지.

    Returns:
        트랜치 종목 행 번호(신호 내림차순, 최대 ``top_n`` 개). 적격이 모자라면 ``None``.
    """
    el = rank_band_eligible(t, sig, adv, cap, in_u, adv_floor=adv_floor, cap_rank=cap_rank)
    if el.size < min_names:
        return None
    idx = np.sort(el)  # core: idx = np.where(ok)[0] (행 순서)
    vals = rank_sig[idx, t]
    keep = np.isfinite(vals)
    idx, vals = idx[keep], vals[keep]
    if min_after_nan and idx.size < min_names:
        return None
    return idx[np.argsort(-vals)[:top_n]]


def r_target(ctx: Ctx, k: int, t: int, tranches: dict[int, np.ndarray | None], flags: Flags, f: int,
             spec: BookSpec = DEFAULT_SPEC) -> tuple[np.ndarray, int]:
    """R 목표 비중(체결일 f 기준, 합 1)과 활성 트랜치 수(PO-7 M3 불변식). 활성 트랜치(k, k−1, … ``spec.n_tranches`` 개)마다 1/n, 트랜치 안 동일가중. 강제 매도·폐지 종목은 뺀다.

    Args:
        ctx: 패널 묶음.
        k: 스텝 번호(격자 순서).
        t: 결정일 열 번호.
        tranches: 스텝 번호 → 트랜치 종목 행 번호(없으면 ``None``).
        flags: 실제 규칙 스위치(강제 매도·폐지 현금화).
        f: 체결일 열 번호.
        spec: 북 규칙(활성 트랜치 수).

    Returns:
        ``(w, n)`` — 길이 = 종목 수인 목표 비중과 활성 트랜치 수.
    """
    nN = ctx.C.shape[0]
    in_u = ctx.in_u(t)
    gone = delisted(ctx, f)
    w = np.zeros(nN)
    parts = []
    for j in range(k, max(-1, k - spec.n_tranches), -1):
        b = tranches.get(j)
        if b is None:
            continue
        b = np.asarray(b, dtype=int)
        if flags.forced_sale:
            b = b[in_u[b]]
        if flags.delist_cash:
            b = b[~gone[b]]
        b = b[np.isfinite(ctx.Cff[b, f])]
        if b.size:
            parts.append(b)
    for b in parts:
        w[b] += 1.0 / (len(parts) * b.size)
    return w, len(parts)
