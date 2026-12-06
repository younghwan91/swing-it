#!/usr/bin/env python
"""PEAD·헤지 판정 재검증 — 정정된 규약 아래에서 원 러너를 다시 돌린다(이슈 #21).

사전등록: ``research/logs/survivorship_bias/REVERIFY_PREREG.md`` (6e16b7c, 결과 전). 이 러너는 그 §9.4 다.
대상 T1~T4 와 팔(BASE·A1·A2·A3·M9·ALL), 비용, 보고 열, 바는 그 문서가 정한다. 이 파일은 숫자만 낸다(리포터, 판정 없음).

- T1 ``survivorship_bias_gate.py`` "full" 팔 = ``staggered_backtest(**BASELINE)``. 엔진이 비용을 떼지 않으므로(A4)
  기간당 ``왕복 비용 / n_tranches`` 를 사후 차감한다(§5, 상한).
- T2 ``pead_gate.py`` → ``extract_trades`` + ``prop_gate`` + ``random_entry_control``(200회, seed 0).
- T3 ``pead_rank_ic(horizon=60, adv_floor=20000, n_regimes=4)``.
- T4 ``regime_switch.py`` 사전등록 상수 그대로 — always-on 헤지 북과 국면 스위치 바 5개.

팔은 규약 스위치만 바꾼다. A1 = 진입 지연 1(신호·거래대금 패널을 한 거래일 뒤로), A2 = 마지막 관측 종가 청산,
A3 = ``load_yoy_strict`` 기본 인자, M9 = ``universe_market_return(adv_exclude_today=True)``.
T3·T4 의 A2 와 ALL 은 krx-quant-core 에 ``delisting_exit`` 가 생길 때까지 VOID 다. A2 를 뺀 ALL 은 "중간, A2 없음"으로만 낸다.

데이터 끝: T1~T3 ``2026-08-14``, T4 ``2026-08-26`` (원 실행에 맞춤, 애프터마켓 오염 앞). 가격은 T4 끝까지 한 번 읽고
T1~T3 은 그날까지 자른다(``read_prices(end=...)`` 와 같은 행).

실행(한 프로세스, 스레드 1):

    NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        uv run --extra pg python research/experiments/pead_reverify.py
    uv run python research/experiments/pead_reverify.py --render   # RESULTS.json → 표(markdown) 출력
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from swing_it.engine.panels import price_arrays, resolve_signal  # noqa: E402
from swing_it.features.earnings_asof import load_yoy_strict  # noqa: E402
from swing_it.features.fundamentals import _yoy_vec, earnings_yoy_panel  # noqa: E402
from swing_it.pipeline import Stage, require_stage  # noqa: E402
from swing_it.storage import (  # noqa: E402
    connect, db_default, load_env_db, read_earnings, read_periodic_filings, read_prices)
from swing_it.strategies.hedge import universe_market_return  # noqa: E402
from swing_it.strategies.pead import (  # noqa: E402
    _lag_columns, _summarize, pead_backtest, pead_rank_ic, staggered_backtest)
from swing_it.strategies.regime import ma_regime_state, market_index_level, monthly_state  # noqa: E402

from research.experiments.pead_gate import OUT_DIR as T2_LEDGER_DIR, extract_trades  # noqa: E402
from research.experiments.pead_refinement import (  # noqa: E402
    ADV_WINDOW, BASELINE, MIN_NAMES, START_INDEX, _context)
from research.experiments.regime_switch import (  # noqa: E402
    COST as T4_COST, HELD_OUT_MONTHS, HORIZON as T4_HORIZON, LIQ_FLOOR, MA_WINDOW,
    START_INDEX as T4_START, SWITCH_COST, evaluate, hedged_monthly, market_monthly, mdd_of, row, to_monthly)
from prop_gate import prop_gate, random_entry_control  # noqa: E402 — research/experiments 가 sys.path[0]

PIPELINE = ("pead_reverify", Stage.BACKTEST)

PREREG = "research/logs/survivorship_bias/REVERIFY_PREREG.md"
OUT = ROOT / "research" / "logs" / "pead_reverify"
END_PEAD = "2026-08-14"   # T1·T2·T3 (원 실행 2026-08-15 의 데이터 끝)
END_T4 = "2026-08-26"     # T4 (원 실행 2026-08-27)
RT_1X = 0.00415           # 왕복 41.5bp (레포 판정 기준)
T1_COSTS = {"0": 0.0, "1x": RT_1X, "2x": 2 * RT_1X}
N_TRANCHES = BASELINE["horizon"] // BASELINE["step"]
CONTAM_FROM = "2024-01-01"  # 봉인 구간 — "오염, 증거 아님"
N_SAMPLES = 15
EARN_COLS = ("code", "period", "avail_date", "knowledge_date", "netinc", "netinc_prior")


# ------------------------------------------------------------------ 데이터

def load_prices(con, end: str) -> pd.DataFrame:
    """정문 가격(수정주가 표, 폐지 포함). ``end`` 까지."""
    p = read_prices(con, cols=("code", "date", "close", "trade_value"), end=end)
    p["code"] = p["code"].astype(str)
    p["date"] = p["date"].astype(str)
    return p


def base_yoy(con, until: str, dates: list[str]) -> pd.DataFrame:
    """발표 규약 신호: avail_date 단일 축 + 정정 버전 이중 시간축(``pead_refinement.load_data`` 와 같은 변환)."""
    ea = read_earnings(con, all_versions=True, until=until, cols=EARN_COLS)
    ea["code"] = ea["code"].astype(str)
    ea["avail_date"] = ea["avail_date"].astype(str)
    ea["yoy"] = _yoy_vec(ea["netinc"], ea["netinc_prior"])
    return earnings_yoy_panel(ea.dropna(subset=["yoy"]), dates, knowledge_col="knowledge_date")


def strict_yoy(con, codes: list[str], dates: list[str], end: str) -> tuple[pd.DataFrame, dict]:
    """A3 신호: ``load_yoy_strict`` 기본 인자 → 긴 형식(code·date·yoy)."""
    wide, info = load_yoy_strict(con, codes, dates, end)
    w = pd.DataFrame(wide, index=[str(c) for c in codes], columns=list(dates))
    w.index.name = "code"
    w.columns.name = "date"
    long = w.stack().rename("yoy").reset_index()
    return long[["code", "date", "yoy"]], info


def asof_samples(con, end: str, dates: list[str], n: int, seed: int) -> list[dict]:
    """A3 검증 표본 — 정기보고서 첫 접수일이 avail_date 보다 늦은 행(규칙이 날짜를 바꾸는 행)."""
    from swing_it.features.earnings_asof import asof_known_dates
    ea = read_earnings(con, all_versions=True, until=end, cols=EARN_COLS)
    ea = ea.drop_duplicates(subset=["code", "period"], keep="first")
    per = read_periodic_filings(con, end)
    rows, _ = asof_known_dates(ea, per, dates)
    late = rows[rows["per"].notna() & (rows["per"] > rows["avail_date"])
                & (rows["avail_date"] >= pd.Timestamp("2019-01-01"))]
    rng = np.random.default_rng(seed)
    pick = late.iloc[rng.choice(len(late), size=min(n, len(late)), replace=False)] if len(late) else late
    return [{"code": r.code, "period": str(r.period), "avail_date": str(r.avail_date)[:10],
             "per_first_periodic_rcept": str(r.per)[:10], "known_date": r.known_date}
            for r in pick.itertuples()]


# ------------------------------------------------------------------ T1

def _adv(V: np.ndarray, nD: int) -> np.ndarray:
    adv = np.full_like(V, np.nan)
    for j in range(ADV_WINDOW, nD):
        adv[:, j] = np.nanmean(V[:, j - ADV_WINDOW:j], axis=1)
    return adv


def t1_legs(pa, yoy_panel: pd.DataFrame, *, entry_lag: int, delisting_exit: bool) -> tuple[list[tuple], np.ndarray]:
    """스태거드 엔진의 북을 다시 짜 구간(step일) 다리를 낸다 — 검증 표본용. 기간 초과를 엔진 ``net`` 과 대조한다."""
    h, step, top_n, floor = BASELINE["horizon"], BASELINE["step"], BASELINE["top_n"], BASELINE["adv_floor"]
    C, V, dates = pa.C, pa.V, pa.dates
    sig, _ = resolve_signal(yoy_panel, None, pa.codes, dates)
    if entry_lag:
        sig = _lag_columns(sig, entry_lag)
        V = _lag_columns(V, entry_lag)
    nD = len(dates)
    adv = _adv(V, nD)
    C_ff = pd.DataFrame(C).ffill(axis=1).to_numpy(float) if delisting_exit else None
    books: dict[int, np.ndarray | None] = {}

    def elig(t):
        return np.isfinite(sig[:, t]) & (adv[:, t] >= floor)

    def book(t):
        if t not in books:
            idx = np.where(elig(t))[0]
            books[t] = idx[np.argsort(-sig[idx, t])[:top_n]] if idx.size >= MIN_NAMES else None
        return books[t]

    legs, per = [], []
    for t in range(START_INDEX, nD - step - 1, step):
        uni = np.where(elig(t))[0]
        if uni.size < MIN_NAMES:
            continue
        ret = C[:, t + step] / C[:, t] - 1.0
        gone = np.zeros(C.shape[0], bool)
        if C_ff is not None:
            gone = np.isfinite(C[:, t]) & ~np.isfinite(C[:, t + step])
            ret[gone] = C_ff[gone, t + step] / C[gone, t] - 1.0
        bench = float(np.nanmean(ret[uni]))
        ex = []
        for k in range(max(1, h // step)):
            b = book(t - k * step)
            if b is None:
                continue
            ex.append(float(np.nanmean(ret[b])) - bench)
            legs.extend((int(i), t, t - k * step, float(ret[i]), bool(gone[i]), bench, float(sig[i, t - k * step]))
                        for i in b)
        if ex:
            per.append(float(np.mean(ex)))
    return legs, np.array(per)


def t1_summary(periods: pd.DataFrame) -> dict:
    out = {"costs": {}}
    for name, rt in T1_COSTS.items():
        p = periods.copy()
        p["net"] = p["gross"] - rt / N_TRANCHES
        out["costs"][name] = _summarize(p, BASELINE["step"])
    g = periods["gross"]
    out["book_mean"] = float(periods["book"].mean())
    out["bench_mean"] = float(periods["bench"].mean())
    out["uni_mean"] = float(periods["n_universe"].mean())
    yr = periods.assign(y=periods["date"].str[:4]).groupby("y")["gross"]
    out["yearly"] = {y: {"n": int(len(s)), "mean_excess_gross": float(s.mean())} for y, s in yr}
    pre = periods["date"] < CONTAM_FROM
    out["split"] = {
        "2017~2023": {"n": int(pre.sum()), "mean_excess_gross": float(g[pre].mean())},
        "2024~ (오염, 증거 아님)": {"n": int((~pre).sum()), "mean_excess_gross": float(g[~pre].mean())},
    }
    out["ex_top5_mean_gross"] = float(np.sort(g.to_numpy())[:-5].mean())
    out["worst_gross"] = float(g.min())
    out["first_date"], out["last_date"] = str(periods["date"].iloc[0]), str(periods["date"].iloc[-1])
    return out


def run_t1(prices, pa, y_base, y_strict, samples: dict) -> dict:
    arms = {
        "BASE": (y_base, {}),
        "A1": (y_base, {"entry_lag": 1}),
        "A2": (y_base, {"delisting_exit": True}),
        "A3": (y_strict, {}),
        "ALL": (y_strict, {"entry_lag": 1, "delisting_exit": True}),
    }
    res, per_frames = {}, {}
    for arm, (y, kw) in arms.items():
        t0 = time.time()
        periods, s = staggered_backtest(prices, y, **BASELINE, **kw)
        per_frames[arm] = periods
        r = t1_summary(periods)
        r["engine_summary_nocost"] = s
        legs, per = t1_legs(pa, y, entry_lag=kw.get("entry_lag", 0), delisting_exit=kw.get("delisting_exit", False))
        r["legs_replay_max_abs_diff"] = float(np.max(np.abs(per - periods["net"].to_numpy()))) if len(per) == len(periods) \
            else float("nan")
        r["n_legs"] = len(legs)
        r["n_delisting_exit_legs"] = int(sum(lg[4] for lg in legs))
        samples[f"T1_{arm}"] = _leg_samples(legs, pa, kw.get("entry_lag", 0), seed=1)
        res[arm] = r
        print(f"T1 {arm:5} Sharpe0={s['sharpe']:+.4f} t0={s['t_stat']:+.3f} n={s['n']} "
              f"t1x={r['costs']['1x']['t_stat']:+.3f} replay_diff={r['legs_replay_max_abs_diff']:.2e} "
              f"({time.time() - t0:.0f}s)", flush=True)
    # 스위치를 명시적으로 끈 호출 = BASE (1e-9)
    off, _ = staggered_backtest(prices, y_base, **BASELINE, entry_lag=0, delisting_exit=False)
    res["identity_explicit_off_max_abs_diff"] = float(np.max(np.abs(off["net"].to_numpy() - per_frames["BASE"]["net"].to_numpy())))
    for arm in ("A1", "A2", "A3", "ALL"):
        b, a = res["BASE"]["costs"], res[arm]["costs"]
        res[arm]["delta_vs_base"] = {c: {k: a[c][k] - b[c][k] for k in ("sharpe", "t_stat", "mean_net", "cum_net")}
                                     for c in T1_COSTS}
    return res


def _leg_samples(legs, pa, entry_lag: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    fin = [lg for lg in legs if np.isfinite(lg[3])]
    gone = [lg for lg in fin if lg[4]]
    rest = [lg for lg in fin if not lg[4]]
    take_g = gone[:0] if not gone else [gone[i] for i in rng.choice(len(gone), size=min(5, len(gone)), replace=False)]
    take_r = [rest[i] for i in rng.choice(len(rest), size=N_SAMPLES - len(take_g), replace=False)]
    out = []
    C, dates, codes = pa.C, pa.dates, pa.codes
    step = BASELINE["step"]
    for i, t, t_sel, r, g, bench, sv in take_g + take_r:
        last = np.where(np.isfinite(C[i, :t + step + 1]))[0][-1]
        out.append({
            "code": codes[i], "tranche_entry_date": dates[t_sel],
            "info_date": dates[t_sel - entry_lag], "signal": sv,
            "leg_start": dates[t], "leg_end": dates[t + step],
            "close_start": float(C[i, t]), "close_end": float(C[i, t + step]) if np.isfinite(C[i, t + step]) else None,
            "exit_close_used": float(C[i, last]), "exit_close_date": dates[last],
            "delisting_exit": g, "leg_return": r, "period_bench": bench,
        })
    return out


# ------------------------------------------------------------------ T2

def t2_ctx(pa, yoy_panel: pd.DataFrame, entry_lag: int) -> dict:
    """``pead_refinement._context`` 와 같은 패널. ``entry_lag`` 면 신호·거래대금을 한 거래일 뒤로(A1)."""
    sig, _ = resolve_signal(yoy_panel, None, pa.codes, pa.dates)
    V = pa.V
    if entry_lag:
        sig = _lag_columns(sig, entry_lag)
        V = _lag_columns(V, entry_lag)
    nD = len(pa.dates)
    return {"C": pa.C, "dates": pa.dates, "adv": _adv(V, nD), "sig_m": sig, "nD": nD}


def _t(x):
    x = np.asarray(x, float)
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 and x.std() > 0 else float("nan")


def run_t2(prices, pa, y_base, y_strict, samples: dict) -> dict:
    arms = {
        "BASE": (y_base, 0, False, False),
        "A1": (y_base, 1, False, False),
        "A2": (y_base, 0, True, False),
        "A3": (y_strict, 0, False, True),
        "ALL": (y_strict, 1, True, True),
    }
    out = {}
    # 원 경로(pead_gate.main 과 같다)와 명시적으로 끈 호출 대조
    ent0, exc0 = extract_trades(_context(prices, y_base), **BASELINE)
    ctx_off = t2_ctx(pa, y_base, 0)
    ent_off, exc_off = extract_trades(ctx_off, **BASELINE, delisting_exit=False)
    out["identity_explicit_off"] = {
        "same_entries": bool(np.array_equal(ent0, ent_off)),
        "max_abs_diff": float(np.max(np.abs(exc0 - exc_off))) if len(exc0) == len(exc_off) else float("nan")}
    for arm, (y, lag, dex, asof) in arms.items():
        t0 = time.time()
        ctx = ctx_off if (y is y_base and lag == 0) else t2_ctx(pa, y, lag)
        ent, exc, rows = extract_trades(ctx, **BASELINE, delisting_exit=dex, detail=True)
        config = dict(BASELINE, entry_lag=lag, delisting_exit=dex, earnings_asof=asof)
        rep = prop_gate(ent, exc, stop=1.0, label="pead", log_dir=T2_LEDGER_DIR, config=config, verbose=False)
        null = random_entry_control(ent, exc, 1.0, n_per_draw=len(exc), n_draws=200, seed=0, verbose=False)
        oos = ent >= "2022-01-01"
        pc = rep["primary_cost"]
        oos_r = np.sort(exc[oos] - pc)[::-1]
        srt = np.sort(exc)[::-1]
        pos_mass = exc[exc > 0].sum()
        r = {
            "n_total": rep["n_total"], "entry_range": rep["entry_range"],
            "n_delisting_exit": int(sum(x[3] for x in rows)),
            "folds": [{k: fr[k] for k in ("test_window", "n", "expectancy_R", "positive", "inside_train")}
                      for fr in rep["folds"]["rows"]],
            "folds_gross_t": _fold_t(ent, exc),
            "clean_oos": [rep["folds"]["clean_oos_positive"], rep["folds"]["clean_oos_valid"]],
            "raw": [rep["folds"]["raw_positive"], rep["folds"]["raw_valid"]],
            "cost_sweep": [{k: cs[k] for k in ("cost", "oos_n", "oos_expectancy_R", "clean_fold_positive",
                                               "clean_fold_valid")} for cs in rep["cost_sweep"]],
            "oos_mean_at_83bp": float((exc[oos] - 2 * RT_1X).mean()),
            "oos_mean_gross": float(exc[oos].mean()),
            "untouched": {"lo": rep["untouched"]["lo"], "hi": rep["untouched"]["hi"], "n": rep["untouched"]["n"],
                          "mean": rep["untouched"]["expectancy_R"]},
            "null": {"oos_mean": null["oos_expectancy_R_mean"], "oos_p95": null["oos_expectancy_R_p95"],
                     "clean_all_positive_frac": null["clean_all_positive_frac"]},
            "oos_primary": {"mean": float(oos_r.mean()), "ex_top5": float(oos_r[5:].mean()),
                            "ex_top20": float(oos_r[20:].mean()),
                            "skew": rep["distribution"]["skew"], "win_rate": rep["distribution"]["win_rate"],
                            "payoff": rep["distribution"]["payoff"],
                            "monster_top5": rep["fragility"]["monster_share_top5"],
                            "monster_top20": rep["fragility"]["monster_share_top20"]},
            "full_gross": {"n": int(len(exc)), "mean": float(exc.mean()), "win_rate": float(np.mean(exc > 0)),
                           "skew": float(((exc - exc.mean()) ** 3).mean() / exc.std() ** 3),
                           "ex_top5": float(srt[5:].mean()), "ex_top20": float(srt[20:].mean()),
                           "top5_share_of_pos": float(srt[:5].sum() / pos_mass),
                           "top20_share_of_pos": float(srt[:20].sum() / pos_mass)},
            "deflation": _defl(rep["gate_report"].get("deflation")),
            "primary_cost": pc, "config": config,
        }
        samples[f"T2_{arm}"] = _trade_samples(rows, exc, pa, lag, seed=2)
        out[arm] = r
        print(f"T2 {arm:5} n={r['n_total']} clean={r['clean_oos']} oos46={r['cost_sweep'][0]['oos_expectancy_R']:+.5f} "
              f"null_p95={r['null']['oos_p95']:+.5f} unt={r['untouched']['mean']:+.5f} ({time.time() - t0:.0f}s)",
              flush=True)
    for arm in ("A1", "A2", "A3", "ALL"):
        out[arm]["delta_vs_base"] = {
            "oos_mean_46bp": out[arm]["cost_sweep"][0]["oos_expectancy_R"] - out["BASE"]["cost_sweep"][0]["oos_expectancy_R"],
            "untouched": out[arm]["untouched"]["mean"] - out["BASE"]["untouched"]["mean"],
            "n_total": out[arm]["n_total"] - out["BASE"]["n_total"]}
    return out


def _defl(d):
    if not d:
        return None
    return {"n_trials": d["n_trials"], "observed_sharpe": d["observed_sharpe"], "deflated_sharpe": d["deflated_sharpe"],
            "prob_deflated_sharpe": d["prob_deflated_sharpe"],
            "t_haircut_multiple": d["t_haircut"]["haircut_multiple"],
            "adjusted_hurdle_t": d["t_haircut"]["adjusted_hurdle_t"]}


def _fold_t(ent, exc) -> list[dict]:
    from swing_it.validation.walkforward import FOLDS
    out = []
    for f in FOLDS:
        m = (ent >= f.test_lo) & (ent < f.test_hi)
        r = exc[m]
        if len(r) >= 5:
            out.append({"window": f"{f.test_lo[:7]}~{f.test_hi[:7]}", "n": int(len(r)),
                        "mean_gross": float(r.mean()), "t": _t(r)})
    return out


def _trade_samples(rows, exc, pa, entry_lag: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    gi = [k for k, x in enumerate(rows) if x[3]]
    ri = [k for k, x in enumerate(rows) if not x[3]]
    take = list(rng.choice(gi, size=min(5, len(gi)), replace=False)) if gi else []
    take += list(rng.choice(ri, size=N_SAMPLES - len(take), replace=False))
    C, dates, codes = pa.C, pa.dates, pa.codes
    step = BASELINE["step"]
    out = []
    for k in take:
        i, t, bench, g = rows[k]
        last = np.where(np.isfinite(C[i, :t + step + 1]))[0][-1]
        out.append({"code": codes[i], "entry_date": dates[t], "info_date": dates[t - entry_lag],
                    "exit_date": dates[t + step], "close_entry": float(C[i, t]),
                    "close_exit": float(C[i, t + step]) if np.isfinite(C[i, t + step]) else None,
                    "exit_close_used": float(C[i, last]), "exit_close_date": dates[last], "delisting_exit": g,
                    "trade_return": float(exc[k] + bench), "bench": bench, "excess": float(exc[k])})
    return out


# ------------------------------------------------------------------ T3

def run_t3(prices, y_base, y_strict) -> dict:
    out = {}
    for arm, y in (("BASE", y_base), ("A3", y_strict)):
        t0 = time.time()
        r = pead_rank_ic(prices, y, horizon=60, adv_floor=20000.0, n_regimes=4)
        out[arm] = r
        print(f"T3 {arm:5} IC={r['ic_mean']:+.4f} NW-t={r['ic_nw_t']:+.2f} ({time.time() - t0:.0f}s)", flush=True)
    out["A2"] = out["ALL"] = "VOID — krx-quant-core rank_ic 에 delisting_exit 없음(사전등록 §3)"
    out["ALL_without_A2_interim"] = "A3 와 같다(T3 은 A1 해당 없음) — 중간, A2 없음"
    return out


# ------------------------------------------------------------------ T4

def t4_arm(prices, panel, adv_excl: bool, *, cost: float = T4_COST) -> dict:
    daily_mkt = universe_market_return(prices, adv_floor=LIQ_FLOOR, adv_exclude_today=adv_excl)
    mkt = market_monthly(daily_mkt)
    level = market_index_level(daily_mkt)
    pe_lo, _ = pead_backtest(prices, panel, horizon=T4_HORIZON, adv_floor=LIQ_FLOOR, cost_one_way=cost,
                             long_only=True, start_index=T4_START)
    book = hedged_monthly(to_monthly(pe_lo), mkt)
    state_m = monthly_state(ma_regime_state(level, window=MA_WINDOW))
    res = evaluate(book, state_m)
    res2 = evaluate(book, state_m, switch_cost=SWITCH_COST * 2)
    idx = book.index
    mid, held = idx[len(idx) // 2], idx[-HELD_OUT_MONTHS]
    parts = {}
    for label, sl in (("first_half", book[idx < mid]), ("second_half", book[idx >= mid]),
                      ("explore", book[idx < held]), ("held_out", book[idx >= held])):
        r = evaluate(sl, state_m)
        parts[label] = {"months": len(r["switched"]), "mdd_always": mdd_of(r["always"]),
                        "mdd_switch": mdd_of(r["switched"]), "mdd_delta": r["mdd_delta"], "shp_switch": r["shp_act"]}

    def bar12(r):
        b1 = (mdd_of(r["switched"]) > r["mdd_null_p90"]) and (r["shp_act"] >= r["shp_null_med"])
        b2 = (r["mdd_delta"] > 0) and (r["shp_act"] >= 0.95 * r["shp_always"])
        return b1, b2

    b1, b2 = bar12(res)
    c1, c2 = bar12(res2)
    s4 = np.sign([parts["first_half"]["mdd_delta"], parts["second_half"]["mdd_delta"]])
    s5 = np.sign([parts["explore"]["mdd_delta"], parts["held_out"]["mdd_delta"]])
    always, switched = row("always-on", res["always"]), row("switch", res["switched"])
    return {
        "always_on": {k: always[k] for k in ("n", "ann_ret", "ann_vol", "sharpe", "mdd", "nw_t")},
        "switched": {k: switched[k] for k in ("n", "ann_ret", "ann_vol", "sharpe", "mdd", "nw_t")},
        "duty_on": res["duty_on"], "n_switches": res["n_switches"], "mdd_delta": res["mdd_delta"],
        "mdd_pct": res["mdd_pct"], "mdd_null_med": res["mdd_null_med"], "mdd_null_p90": res["mdd_null_p90"],
        "shp_act": res["shp_act"], "shp_pct": res["shp_pct"], "shp_null_med": res["shp_null_med"],
        "shp_always": res["shp_always"],
        "cost2x": {"mdd_delta": res2["mdd_delta"], "mdd_pct": res2["mdd_pct"], "shp_act": res2["shp_act"],
                   "shp_always": res2["shp_always"], "mdd_switch": mdd_of(res2["switched"]),
                   "mdd_null_p90": res2["mdd_null_p90"], "shp_null_med": res2["shp_null_med"]},
        "parts": parts,
        "bars": {"1_null": bool(b1), "2_vs_always": bool(b2), "3_cost2x": bool(c1 and c2),
                 "4_halves_same_sign": bool(s4[0] == s4[1] and s4[0] != 0),
                 "5_heldout_same_sign": bool(s5[0] == s5[1] and s5[0] != 0),
                 "4_both_improve": bool((s4 > 0).all()), "5_both_improve": bool((s5 > 0).all())},
        "_daily_mkt": daily_mkt, "_book": book, "_pe_lo": pe_lo,
    }


def run_t4(prices, y_base, y_strict, samples: dict) -> dict:
    arms = {"BASE": (y_base, False), "A3": (y_strict, False), "M9": (y_base, True), "ALL_without_A2": (y_strict, True)}
    out = {}
    for arm, (y, excl) in arms.items():
        t0 = time.time()
        r = t4_arm(prices, y, excl)
        r2 = t4_arm(prices, y, excl, cost=2 * T4_COST)
        r["always_on_cost2x"] = r2["always_on"]
        out[arm] = r
        print(f"T4 {arm:14} always Sharpe={r['always_on']['sharpe']:.3f} MDD={r['always_on']['mdd']:.3f} "
              f"NW-t={r['always_on']['nw_t']:+.2f} bars={r['bars']} ({time.time() - t0:.0f}s)", flush=True)
    off = universe_market_return(prices, adv_floor=LIQ_FLOOR, adv_exclude_today=False)
    d = off.sub(out["BASE"]["_daily_mkt"]).abs()
    out["identity_explicit_off_max_abs_diff"] = float(d.max())
    out["identity_same_index"] = bool(off.index.equals(out["BASE"]["_daily_mkt"].index))
    samples["T4_monthly_BASE"] = _t4_month_samples(out["BASE"])
    samples["T4_monthly_ALL_without_A2"] = _t4_month_samples(out["ALL_without_A2"])
    samples["M9_adv_flips"] = _m9_samples(prices)
    for arm in ("A3", "M9", "ALL_without_A2"):
        out[arm]["delta_vs_base"] = {k: out[arm]["always_on"][k] - out["BASE"]["always_on"][k]
                                     for k in ("sharpe", "mdd", "nw_t", "ann_ret")}
    for arm in list(arms):
        for k in ("_daily_mkt", "_book", "_pe_lo"):
            out[arm].pop(k)
    out["A2"] = out["ALL"] = "VOID — krx-quant-core rank_tilt_backtest 에 delisting_exit 없음(사전등록 §3)"
    return out


def _t4_month_samples(r) -> list[dict]:
    mkt = market_monthly(r["_daily_mkt"])
    lo = to_monthly(r["_pe_lo"])
    book = r["_book"]
    rng = np.random.default_rng(4)
    pick = sorted(rng.choice(len(book), size=min(N_SAMPLES, len(book)), replace=False))
    return [{"month": str(book.index[k]), "pead_longonly_excess_net": float(lo.get(book.index[k], np.nan)),
             "market_proxy": float(mkt.get(book.index[k], np.nan)), "hedged": float(book.iloc[k])} for k in pick]


def _m9_samples(prices) -> list[dict]:
    """M9 검증 표본 — 당일 포함 ADV 와 당일 제외 ADV 가 50억 문턱의 다른 쪽에 있는 (종목, 날)."""
    tv = prices[["code", "date", "trade_value"]].copy()
    tv["trade_value"] = tv["trade_value"].abs()
    tv = tv.sort_values(["code", "date"])
    g = tv.groupby("code")["trade_value"]
    tv["adv_incl"] = g.rolling(20, min_periods=20).mean().droplevel(0)
    tv["adv_excl"] = tv.groupby("code")["adv_incl"].shift(1)
    flip = tv[(tv["adv_incl"] >= LIQ_FLOOR) != (tv["adv_excl"] >= LIQ_FLOOR)].dropna(subset=["adv_excl"])
    rng = np.random.default_rng(5)
    pick = flip.iloc[rng.choice(len(flip), size=min(N_SAMPLES, len(flip)), replace=False)]
    return [{"code": r.code, "date": r.date, "trade_value_today": float(r.trade_value),
             "adv20_incl_today": float(r.adv_incl), "adv20_excl_today": float(r.adv_excl)} for r in pick.itertuples()]


# ------------------------------------------------------------------ 출력

def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def render(res: dict) -> str:  # noqa: C901 — 표 나열
    L: list[str] = []
    w = L.append

    def f(x, p=3, sign=True):
        return "—" if x is None else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}")

    t1 = res["T1"]
    w("## T1 — 스태거드 롱온리 초과(H60/step20/top40, ADV≥200억)")
    w("")
    w(f"BASE 와 스위치를 명시적으로 끈 호출의 기간 초과 최대 차: {t1['identity_explicit_off_max_abs_diff']:.1e}. "
      "다리 재현(검증 표본용 재구성)과 엔진 net 의 최대 차는 팔별 표 끝 열.")
    w("")
    for c in T1_COSTS:
        w(f"### 비용 {c} (왕복 {T1_COSTS[c] * 1e4:.1f}bp, 기간당 {T1_COSTS[c] / N_TRANCHES * 1e4:.2f}bp 사후 차감)")
        w("")
        w("| 팔 | n | 기간당 평균 초과 | Sharpe | t | cum | 승률 | 손익비 | 최악 기간 | ΔSharpe vs BASE | Δt |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        if c == "0":
            w("| 발표(참고, 2026-08-15) | 115 | — | +1.495 | +4.271 | +1.885 | 0.661 | — | — | — | — |")
        for arm in ("BASE", "A1", "A2", "A3", "ALL"):
            s = t1[arm]["costs"][c]
            dlt = t1[arm].get("delta_vs_base", {}).get(c)
            w(f"| {arm} | {s['n']} | {s['mean_net'] * 100:+.3f}% | {f(s['sharpe'])} | {f(s['t_stat'])} | "
              f"{f(s['cum_net'])} | {s['hit_rate']:.3f} | {f(s['payoff_ratio'], 2, False)} | {s['worst'] * 100:+.2f}% | "
              f"{f(dlt['sharpe']) if dlt else '—'} | {f(dlt['t_stat']) if dlt else '—'} |")
        w("")
    w("### 북·벤치 분해, 구간, 취약성 (무비용 기간 초과)")
    w("")
    w("| 팔 | 북 평균 | 벤치 평균 | 유니버스 | 2017~2023 평균 (n) | 2024~ 평균 (n, 오염·증거 아님) | 상위 5 기간 제외 평균 | 폐지 청산 다리 | 다리 재현 최대 차 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("BASE", "A1", "A2", "A3", "ALL"):
        r = t1[arm]
        sp = list(r["split"].values())
        w(f"| {arm} | {r['book_mean'] * 100:+.3f}% | {r['bench_mean'] * 100:+.3f}% | {r['uni_mean']:.0f} | "
          f"{sp[0]['mean_excess_gross'] * 100:+.3f}% ({sp[0]['n']}) | {sp[1]['mean_excess_gross'] * 100:+.3f}% ({sp[1]['n']}) | "
          f"{r['ex_top5_mean_gross'] * 100:+.3f}% | {r['n_delisting_exit_legs']} | {r['legs_replay_max_abs_diff']:.1e} |")
    w("")
    years = sorted(t1["BASE"]["yearly"])
    w("### 연도별 기간당 평균 초과(무비용)")
    w("")
    w("| 팔 | " + " | ".join(years) + " |")
    w("|---|" + "---:|" * len(years))
    for arm in ("BASE", "A1", "A2", "A3", "ALL"):
        yy = t1[arm]["yearly"]
        w(f"| {arm} | " + " | ".join(f"{yy[y]['mean_excess_gross'] * 100:+.2f}%" if y in yy else "—" for y in years) + " |")
    w("")

    t2 = res["T2"]
    w("## T2 — 개별 트레이드 게이트(분산형, 20일 초과수익, stop=1.0 → R = 초과수익)")
    w("")
    ido = t2["identity_explicit_off"]
    w(f"원 경로(`_context` + `extract_trades` 기본)와 명시적으로 끈 호출: 진입 같음 {ido['same_entries']}, 최대 차 {ido['max_abs_diff']:.1e}.")
    w("")
    w("| 팔 | n | 폐지 청산 | clean-OOS k/N | raw k/6 | OOS 평균 46bp | 무작위 널 OOS 평균 | 널 p95 | 손 안 댄 창 평균 (n) | OOS 83bp | OOS 80bp | OOS 100bp | OOS 150bp |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    w("| 발표(참고, 분산형 대조) | OOS 2237 | — | — | — | +0.0032 | — | — | — | — | — | — | — |")
    for arm in ("BASE", "A1", "A2", "A3", "ALL"):
        r = t2[arm]
        cs = {round(c["cost"] * 1e4): c["oos_expectancy_R"] for c in r["cost_sweep"]}
        w(f"| {arm} | {r['n_total']} | {r['n_delisting_exit']} | {r['clean_oos'][0]}/{r['clean_oos'][1]} | "
          f"{r['raw'][0]}/{r['raw'][1]} | {f(cs[46], 5)} | {f(r['null']['oos_mean'], 5)} | {f(r['null']['oos_p95'], 5)} | "
          f"{f(r['untouched']['mean'], 5)} ({r['untouched']['n']}) | {f(r['oos_mean_at_83bp'], 5)} | {f(cs[80], 5)} | "
          f"{f(cs[100], 5)} | {f(cs[150], 5)} |")
    w("")
    w("### 폴드별(무비용 초과, n·평균·t)")
    w("")
    wins = [x["window"] for x in t2["BASE"]["folds_gross_t"]]
    w("| 팔 | " + " | ".join(wins) + " |")
    w("|---|" + "---|" * len(wins))
    for arm in ("BASE", "A1", "A2", "A3", "ALL"):
        fm = {x["window"]: x for x in t2[arm]["folds_gross_t"]}
        w(f"| {arm} | " + " | ".join(
            f"{fm[x]['n']} · {fm[x]['mean_gross'] * 100:+.2f}% · t {fm[x]['t']:+.2f}" if x in fm else "—" for x in wins) + " |")
    w("")
    w("### 분포·취약성")
    w("")
    w("| 팔 | OOS(46bp) 평균 | 상위 5 제외 | 상위 20 제외 | 왜도 | 승률 | 손익비 | monster 5 | monster 20 | 전체 무비용 평균 | 전체 상위 5 제외 | 전체 상위 20 제외 | 전체 왜도 | DSR N | deflated SR | P(SR>SR0) |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ("BASE", "A1", "A2", "A3", "ALL"):
        o, g, d = t2[arm]["oos_primary"], t2[arm]["full_gross"], t2[arm]["deflation"] or {}
        w(f"| {arm} | {f(o['mean'], 5)} | {f(o['ex_top5'], 5)} | {f(o['ex_top20'], 5)} | {f(o['skew'], 2)} | "
          f"{o['win_rate']:.1%} | {f(o['payoff'], 2, False)} | {o['monster_top5']:.0%} | {o['monster_top20']:.0%} | "
          f"{f(g['mean'], 5)} | {f(g['ex_top5'], 5)} | {f(g['ex_top20'], 5)} | {f(g['skew'], 2)} | "
          f"{d.get('n_trials', '—')} | {f(d.get('deflated_sharpe'), 3)} | "
          f"{'—' if d.get('prob_deflated_sharpe') is None else format(d['prob_deflated_sharpe'], '.1%')} |")
    w("")

    t3 = res["T3"]
    w("## T3 — 일별 순위 IC(H60, ADV≥200억)")
    w("")
    w("| 팔 | IC 평균 | NW-t | 양수 비율 | 일수 | 레짐 1 | 레짐 2 | 레짐 3 | 레짐 4 |")
    w("|---|---:|---:|---:|---:|---|---|---|---|")
    w("| 발표(참고) | — | +5.43 | — | — | 4/4 양수 | | | |")
    for arm in ("BASE", "A3"):
        r = t3[arm]
        regs = " | ".join(f"{g['start']}~{g['end']}: {g['ic_mean']:+.4f} (t {g['nw_t']:+.2f})" for g in r["regimes"])
        w(f"| {arm} | {r['ic_mean']:+.4f} | {r['ic_nw_t']:+.2f} | {r['frac_positive']:.1%} | {r['n_days']} | {regs} |")
    w("| A2 | VOID | | | | | | | |")
    w("| ALL | VOID (A2 없음 중간 = A3) | | | | | | | |")
    w("")

    t4 = res["T4"]
    w("## T4 — 배포형 PEAD(롱온리 + 인버스 헤지)와 국면 스위치(MA200)")
    w("")
    w(f"BASE 시장 대용치와 `adv_exclude_today=False` 명시 호출의 최대 차: {t4['identity_explicit_off_max_abs_diff']:.1e} "
      f"(같은 인덱스 {t4['identity_same_index']}).")
    w("")
    w("| 팔 | always-on 월수 | 연율 | 변동성 | Sharpe | MDD | NW-t | 편도 68bp Sharpe | 68bp MDD | ΔSharpe vs BASE |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    w("| 발표(참고, 2026-08-27) | 101 | — | — | 0.85 | −9.4% | +2.14 | — | — | — |")
    for arm in ("BASE", "A3", "M9", "ALL_without_A2"):
        a, a2 = t4[arm]["always_on"], t4[arm]["always_on_cost2x"]
        dl = t4[arm].get("delta_vs_base")
        w(f"| {arm} | {a['n']} | {a['ann_ret']:+.1%} | {a['ann_vol']:.1%} | {a['sharpe']:.3f} | {a['mdd']:.1%} | "
          f"{a['nw_t']:+.2f} | {a2['sharpe']:.3f} | {a2['mdd']:.1%} | {f(dl['sharpe']) if dl else '—'} |")
    w("| A2 · ALL | VOID | | | | | | | | |")
    w("")
    w("### 국면 스위치 바 5개(원 사전등록 그대로)")
    w("")
    w("| 팔 | 스위치 Sharpe | 스위치 MDD | 듀티 | 스위치 수 | MDD 변화 | MDD 널 백분위 | 널 p90 | Sharpe 널 백분위 | 널 중앙 Sharpe | 2배: MDD 변화 · 백분위 · Sharpe | 전반/후반 MDD 변화 | 탐색/손 안 댄 창 MDD 변화 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    w("| 발표(참고) | 0.56 | −9.1% | 64% | — | +0.3%p | 53% | −6.0% | 52% | — | −0.7%p | −0.7 / +0.3%p | −0.0%p |")
    for arm in ("BASE", "A3", "M9", "ALL_without_A2"):
        r = t4[arm]
        p = r["parts"]
        c2 = r["cost2x"]
        w(f"| {arm} | {r['switched']['sharpe']:.3f} | {r['switched']['mdd']:.1%} | {r['duty_on']:.0%} | {r['n_switches']} | "
          f"{r['mdd_delta'] * 100:+.2f}%p | {r['mdd_pct']:.0%} | {r['mdd_null_p90']:.1%} | {r['shp_pct']:.0%} | "
          f"{r['shp_null_med']:.3f} | {c2['mdd_delta'] * 100:+.2f}%p · {c2['mdd_pct']:.0%} · {c2['shp_act']:.3f} | "
          f"{p['first_half']['mdd_delta'] * 100:+.2f} / {p['second_half']['mdd_delta'] * 100:+.2f}%p | "
          f"{p['explore']['mdd_delta'] * 100:+.2f} / {p['held_out']['mdd_delta'] * 100:+.2f}%p |")
    w("")
    w("| 팔 | 바 1 널 초과 | 바 2 always 대비 | 바 3 비용 2배 | 바 4 전·후반 같은 부호 | 바 5 탐색·손 안 댄 창 같은 부호 | (참고) 4 양쪽 개선 | (참고) 5 양쪽 개선 |")
    w("|---|---|---|---|---|---|---|---|")
    for arm in ("BASE", "A3", "M9", "ALL_without_A2"):
        b = t4[arm]["bars"]
        m = {True: "충족", False: "미달"}
        w(f"| {arm} | {m[b['1_null']]} | {m[b['2_vs_always']]} | {m[b['3_cost2x']]} | {m[b['4_halves_same_sign']]} | "
          f"{m[b['5_heldout_same_sign']]} | {m[b['4_both_improve']]} | {m[b['5_both_improve']]} |")
    w("")
    return "\n".join(L)


def diag_t4(con) -> dict:
    """§7 규칙 5 원인 조사(진단, 팔 아님): T4 BASE 를 원 ``regime_switch.load_frames`` 의 실적 읽기(최신 버전만, 상한 없음)로.

    가격은 같은 ``end`` 로 읽는다(원 러너는 표 전체를 읽었다 — 지금 그러면 애프터마켓 오염 구간까지 읽는다).
    사전등록 팔과의 차이는 실적 읽기 하나뿐이다. 나머지 차이(가격 표 수리·백필, 코드 이관)는 이것으로 가를 수 없다.
    """
    prices = load_prices(con, END_T4)
    ea = read_earnings(con, cols=("code", "period", "avail_date", "netinc", "netinc_prior", "knowledge_date"))
    ea["yoy"] = _yoy_vec(ea["netinc"], ea["netinc_prior"])
    dates = sorted(prices["date"].unique())
    panel = earnings_yoy_panel(ea.dropna(subset=["yoy"]), dates, knowledge_col="knowledge_date")
    r = t4_arm(prices, panel, False)
    book = r.pop("_book")
    for k in ("_daily_mkt", "_pe_lo"):
        r.pop(k)
    r["book_first_month"], r["book_last_month"] = str(book.index[0]), str(book.index[-1])
    r["price_first_date"], r["price_last_date"] = dates[0], dates[-1]
    r["earnings_rows_latest_version"] = int(len(ea))
    r["earnings_rows_after_end"] = int((pd.to_datetime(ea["avail_date"]) > pd.Timestamp(END_T4)).sum())
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description="PEAD·헤지 재검증(사전등록 REVERIFY_PREREG.md)")
    ap.add_argument("--render", action="store_true", help="RESULTS.json 을 읽어 표만 출력(DB 안 읽음)")
    ap.add_argument("--diag-t4", action="store_true",
                    help="§7 규칙 5 원인 조사: T4 BASE 를 원 러너의 실적 읽기로(DIAG_T4.json, 판정 아님)")
    args = ap.parse_args()
    require_stage(*PIPELINE)

    if args.diag_t4:
        load_env_db()
        con = connect(db_default())
        d = diag_t4(con)
        con.close()
        (OUT / "DIAG_T4.json").write_text(json.dumps(_jsonable(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        a = d["always_on"]
        print(f"진단 T4 BASE(원 실적 읽기) always-on n={a['n']} Sharpe={a['sharpe']:.3f} MDD={a['mdd']:.3f} "
              f"NW-t={a['nw_t']:+.2f} 월 {d['book_first_month']}~{d['book_last_month']} 가격 {d['price_first_date']}~", flush=True)
        return 0

    if args.render:
        print(render(json.loads((OUT / "RESULTS.json").read_text(encoding="utf-8"))))
        return 0

    t_start = time.time()
    load_env_db()
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect(db_default())
    prices_t4 = load_prices(con, END_T4)
    prices = prices_t4[prices_t4["date"] <= END_PEAD].reset_index(drop=True)
    pa = price_arrays(prices)
    dates, dates_t4 = list(pa.dates), sorted(prices_t4["date"].unique())
    print(f"가격 {prices['code'].nunique()}종목 {len(dates)}일 (~{dates[-1]}), T4 ~{dates_t4[-1]} "
          f"({time.time() - t_start:.0f}s)", flush=True)
    y_base = base_yoy(con, END_PEAD, dates)
    y_strict, info = strict_yoy(con, pa.codes, dates, END_PEAD)
    y_base_t4 = base_yoy(con, END_T4, dates_t4)
    codes_t4 = sorted(prices_t4["code"].unique())
    y_strict_t4, info_t4 = strict_yoy(con, codes_t4, dates_t4, END_T4)
    samples: dict = {"A3_known_dates": asof_samples(con, END_PEAD, dates, N_SAMPLES, seed=3)}
    con.close()
    print(f"신호 준비 끝 ({time.time() - t_start:.0f}s) strict={info} strict_t4={info_t4}", flush=True)

    res: dict = {"prereg": PREREG, "end_pead": END_PEAD, "end_t4": END_T4, "baseline": BASELINE,
                 "n_codes": len(pa.codes), "n_dates": len(dates), "strict_info": info, "strict_info_t4": info_t4}
    res["T1"] = run_t1(prices, pa, y_base, y_strict, samples)
    res["T2"] = run_t2(prices, pa, y_base, y_strict, samples)
    res["T3"] = run_t3(prices, y_base, y_strict)
    res["T4"] = run_t4(prices_t4, y_base_t4, y_strict_t4, samples)
    res["runtime_s"] = time.time() - t_start
    (OUT / "RESULTS.json").write_text(json.dumps(_jsonable(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "SAMPLES.json").write_text(json.dumps(_jsonable(samples), ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    print(f"끝 {res['runtime_s']:.0f}s → {OUT / 'RESULTS.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
