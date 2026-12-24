"""9단계 요약 — 스텝 순수익, IR, 손익비, 보유 구간 기여. 숫자만 낸다. 승률은 내지 않는다."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from swing_it.book.context import StepRec
from swing_it.book.optimized import FACTOR_ALARM

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

ANN_20 = math.sqrt(252.0 / 20)  # 20거래일 스텝의 연환산
LABEL_IC0 = "판단 불가(학습 IC 0)"  # IC_k 가 0 으로 잘린 폴드


def step_returns(recs: list[StepRec], mult: float) -> pd.DataFrame:
    """스텝 순수익 r_k(m) = (1 − m·cost1_k)·(1 + gross_k) − 1 과 벤치 대비 초과.

    Args:
        recs: 스텝 기록.
        mult: 비용 배수(1·2배).

    Returns:
        열 ``t``·``date``·``net``·``bench``·``a``(= net − bench) 인 표.
    """
    df = pd.DataFrame({"t": [r.t for r in recs], "date": [r.date for r in recs],
                       "net": [(1.0 - mult * r.cost1) * (1.0 + r.gross) - 1.0 for r in recs],
                       "bench": [r.bench for r in recs]})
    df["a"] = df["net"] - df["bench"]
    return df


def oos(df: pd.DataFrame, window: tuple[str, str]) -> pd.DataFrame:
    """평가 구간 ``window`` 안의 행만(양 끝 포함).

    Args:
        df: ``date`` 열이 있는 표.
        window: ``(시작, 끝)`` 날짜 문자열.

    Returns:
        구간 안 행, 인덱스를 0 부터 다시 붙인 표.
    """
    d = pd.to_datetime(df["date"])
    return df[(d >= window[0]) & (d <= window[1])].reset_index(drop=True)


def ir(a: ArrayLike, ann: float = ANN_20) -> float:
    """연환산 정보비율 mean/sd(ddof=1)·``ann``. 비유한 값은 뺀다.

    Args:
        a: 스텝 초과수익열.
        ann: 연환산 배수.

    Returns:
        IR. 유한 표본이 2개 미만이거나 표준편차가 0 이면 NaN.
    """
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 2 or a.std(ddof=1) < 1e-12:  # 상수열의 표준편차는 정확히 0 이 아니라 1e-17 쯤이다
        return float("nan")
    return float(a.mean() / a.std(ddof=1) * ann)


def payoff_ratio(x: ArrayLike) -> float:
    """손익비 = 양수 평균 / |음수 평균|.

    Args:
        x: 수익열.

    Returns:
        손익비. 양수나 음수가 하나도 없으면 NaN.
    """
    x = np.asarray(x, dtype=np.float64)
    pos, neg = x[x > 0], x[x < 0]
    return float(pos.mean() / abs(neg.mean())) if pos.size and neg.size else float("nan")


def holding_intervals(recs: list[StepRec], mult: float) -> np.ndarray:
    """보유 구간(종목별 체결 뒤 비중 > 0 이 이어진 스텝) 순기여 = Σ(비중·종목 수익 − m·비용) (PO-6).

    Args:
        recs: 스텝 기록(``contrib`` 를 읽는다).
        mult: 비용 배수.

    Returns:
        보유 구간별 순기여 배열.
    """
    cur: dict[int, float] = {}
    last: dict[int, int] = {}
    done = []
    for r in recs:
        seen = set()
        for i, w, g, c in r.contrib:
            if w > 0:
                if i in cur and last.get(i) != r.k - 1:
                    done.append(cur.pop(i))
                cur[i] = cur.get(i, 0.0) + w * g - mult * c
                last[i] = r.k
                seen.add(i)
            elif i in cur:  # 이번 체결에서 다 판 종목: 매도 비용까지 넣고 닫는다
                done.append(cur.pop(i) - mult * c)
        for i in [i for i in cur if i not in seen and last[i] != r.k]:
            done.append(cur.pop(i))
    done += list(cur.values())
    return np.array(done)


def mask_ic_zero_folds(summary: dict[str, Any], years: Iterable[int | str], label: str = LABEL_IC0) -> dict[str, Any]:
    """IC_k = 0 폴드는 폴드별 항목에서 빼고 라벨로 바꾼다(통합 항목은 그대로).

    Args:
        summary: :func:`book_summary` 결과. 제자리에서 고친다.
        years: IC 가 0 으로 잘린 폴드 연도.
        label: 그 폴드 값 자리에 넣을 라벨.

    Returns:
        고친 ``summary``(같은 객체).
    """
    years = {str(y) for y in years}
    for key in [k for k in summary if k.startswith("folds_IR_")]:
        summary[key] = {y: (label if y in years else v) for y, v in summary[key].items()}
    return summary


def book_summary(recs: list[StepRec], window: tuple[str, str], fold_years: Iterable[int], *,
                 ann: float = ANN_20) -> dict[str, Any]:
    """한 북의 평가 구간(``window``) 요약(비용 1·2배). ``fold_years`` 는 폴드별 IR 의 연도.

    Args:
        recs: 스텝 기록(전 구간).
        window: 평가 구간 ``(시작, 끝)`` 날짜 문자열.
        fold_years: 폴드별 IR 을 낼 연도.
        ann: 스텝 연환산 배수.

    Returns:
        IR·EV·손익비·보유 구간 통계(비용 1·2배별), 폴드별 IR, λ·팩터 몫·비용·회전·종목 수 요약 사전. 승률은 없다.
    """
    out = {}
    for m in (1.0, 2.0):
        df = oos(step_returns(recs, m), window)
        tag = f"{int(m)}x"
        out[f"IR_{tag}"] = ir(df["a"], ann)
        out[f"EV_{tag}"] = float(df["a"].mean())
        out[f"sd_a_{tag}"] = float(df["a"].std(ddof=1))
        out[f"step_payoff_{tag}"] = payoff_ratio(df["a"])
        hi = holding_intervals([r for r in recs if window[0] <= r.date <= window[1]], m)
        out[f"interval_payoff_{tag}"] = payoff_ratio(hi)
        srt = np.sort(hi)[::-1]
        out[f"interval_EV_drop_top5_{tag}"] = float(srt[5:].mean()) if srt.size > 5 else float("nan")
        out[f"interval_skew_{tag}"] = float(stats.skew(hi)) if hi.size > 2 else float("nan")
        out[f"folds_IR_{tag}"] = {str(y): ir(df.loc[pd.to_datetime(df["date"]).dt.year == y, "a"], ann) for y in fold_years}
        out[f"abs_net_mean_{tag}"] = float(df["net"].mean())
    o = [r for r in recs if window[0] <= r.date <= window[1]]
    out["oos_steps"] = len(o)
    out["optimal_share"] = float(np.mean([r.status == "optimal" for r in o])) if o else float("nan")
    out["lam_fail_share"] = float(np.mean([not r.lam_hit for r in o])) if o else float("nan")
    out["lam_up_share"] = float(np.mean([(not r.lam_hit) and r.lam_cause == "up" for r in o])) if o else float("nan")
    out["lam_fail_nonup_share"] = (float(np.mean([(not r.lam_hit) and r.lam_cause != "up" for r in o]))
                                   if o else float("nan"))
    fs = np.array([r.factor_share for r in recs], dtype=float)
    out["factor_share_q10_50_90"] = [float(np.nanquantile(fs, q)) for q in (0.1, 0.5, 0.9)] if np.isfinite(fs).any() else None
    alarm = [r for r in recs if np.isfinite(r.factor_share) and r.factor_share > FACTOR_ALARM]
    out["factor_alarm_n"], out["factor_alarm_dates"] = len(alarm), [r.date for r in alarm]
    out["factor_alarm_top3"] = [[r.date, r.alarm_top3] for r in alarm]
    out["lam_causes"] = {c: int(sum(r.lam_cause == c for r in o)) for c in ("up", "down", "gap", "solver")} if o else {}
    out["n_buy_limit_up"] = int(sum(r.n_buy_limit_up for r in recs))
    out["n_dust"] = int(sum(r.n_dust for r in recs))
    ex = np.array([r.exante_20 for r in o], dtype=float)
    out["exante_20_mean"] = float(np.nanmean(ex)) if o else float("nan")
    out["realized_over_exante"] = out["sd_a_1x"] / out["exante_20_mean"] if o else float("nan")
    out["turnover_mean"] = float(np.mean([r.turnover for r in o])) if o else float("nan")
    out["cost1_mean"] = float(np.mean([r.cost1 for r in o])) if o else float("nan")
    out["est_cost_mean"] = float(np.nanmean([r.est_cost for r in o])) if o else float("nan")
    out["names_mean"] = float(np.mean([r.n_names for r in o])) if o else float("nan")
    for key in ("n_forced", "n_delist", "n_frozen", "n_untradeable"):
        out[key] = int(sum(getattr(r, key) for r in recs))
    out["u_excl_mean"] = float(np.nanmean([r.u_excl for r in recs]))
    out["max_w_frozen_max"] = float(max((r.max_w_frozen for r in recs), default=0.0))  # 보고만
    return out
