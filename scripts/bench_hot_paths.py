#!/usr/bin/env python
"""#27 핫패스 벤치 — 옛 구현 대 새 구현의 실행 시간과 피크 메모리(M11~M15, L15).

옛 구현은 ``tests/test_perf_equivalence.py`` 의 ``_old_*`` 를 그대로 가져다 쓴다. 그 파일이 작은 경계 입력에서
새 구현과 정확히 같음을 고정하고, 여기서는 운영 규모의 결정적 합성 입력으로 두 구현을 돌려

* 시간: ``time.perf_counter``, ``--repeat`` 번 중 최소(무거운 항목은 ``--heavy-repeat``),
* 피크 메모리: ``tracemalloc`` — 호출 동안 새로 잡은 파이썬·numpy 메모리의 최고치. 입력은 호출 전에 만들어
  빠지고, 반환값은 들어간다. sqlite 자체의 C 메모리와 pyarrow 버퍼는 tracemalloc 이 못 본다,
* 같음: 큰 입력에서도 두 결과가 정확히 같은지(프레임은 ``check_exact=True``, M12 는 DB 덤프 해시, L15 JSONL 은
  파일 바이트)

를 재서 마크다운 표로 찍는다. 시간은 tracemalloc 을 끈 실행에서만 잰다(추적이 할당마다 비용을 더한다).

DB·네트워크 없이 돈다(M12·L15 JSONL 만 임시 디렉터리에 파일을 쓴다). 표준 라이브러리 + numpy/pandas +
swing_it 만 쓴다(참조 모듈이 pytest 를 import 하므로 ``.[dev]`` 설치가 필요하다). 필수 CI 에 걸지 않는다 —
한 번 돌려 PR 본문에 숫자를 적는 용도다.

실행:
    python scripts/bench_hot_paths.py                  # 전체
    python scripts/bench_hot_paths.py --only M11,M14   # 일부 항목
    python scripts/bench_hot_paths.py --scale 0.05     # 종목 수를 줄여 동작만 확인

규모(기본): 패널 3,000 종목 × 2,500 거래일 = 750만 행(M11 기본 경로·M14·M15·L15 prices_by_day). M11 정정공시
경로는 300 종목(옛 구현이 구간 수 × 종목 수만큼 merge_asof 를 불러 3,000 종목이면 몇 분이 걸린다), M13·L15
yoy_panels 는 1,000 종목. **M12 는 운영 재구축 570만 행 대신 400 종목 × 2,500 일 = 100만 행으로 줄였다** —
옛 경로의 튜플 리스트를 tracemalloc 이 블록마다 추적하면 그것만으로 수 GB 가 더 들어 러너 메모리·시간 안에
끝나지 않을 수 있다. 메모리는 행 수에 비례하므로 표의 행 수로 570만 행을 환산한다(``--m12-codes 2280`` 이면
약 570만 행).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib.util
import math
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from swing_it import storage
from swing_it.engine.panels import yoy_panels
from swing_it.features.fundamentals import combined_signal, earnings_yoy_panel
from swing_it.features.volatility import realized_vol_panel
from swing_it.news.judge import append_jsonl
from swing_it.news.pairs import CALENDAR_CODE, prices_by_day
from swing_it.price_adjust import rebuild_adjusted_table
from swing_it.storage import DAILY_BAR_COLUMNS
from swing_it.strategies.hedge import universe_market_return

REPO = Path(__file__).resolve().parent.parent
REFERENCE = REPO / "tests" / "test_perf_equivalence.py"
MIB = 1024.0 * 1024.0
KN = "knowledge_date"
ITEMS = ("M11", "M12", "M13", "M14", "M15", "L15")


def load_reference() -> ModuleType:
    """``tests/test_perf_equivalence.py`` 를 파일 경로로 읽는다(``tests`` 이름의 다른 설치 패키지와 엇갈리지 않게).

    Returns:
        옛 구현 ``_old_*`` 를 담은 모듈.
    """
    spec = importlib.util.spec_from_file_location("perf_equivalence_reference", REFERENCE)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {REFERENCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- 측정 -----------------------------------------------------------------------


@dataclass
class Case:
    """벤치 한 줄 — 같은 입력에 옛·새 함수를 돌린다.

    Attributes:
        item: 이슈 항목(M11 등).
        case: 무엇을 재는지 한 줄.
        rows: 입력 규모 설명.
        old: 옛 구현 호출. ``setup`` 결과를 받는다.
        new: 새 구현 호출. ``setup`` 결과를 받는다.
        setup: 실행마다 새 입력을 만든다(시간·메모리에 안 들어간다). ``None`` 이면 ``None`` 을 넘긴다.
        heavy: 무거운 항목이면 ``--heavy-repeat`` 번만 잰다.
        same: 두 결과가 같은가. 기본은 :func:`same`.
    """

    item: str
    case: str
    rows: str
    old: Callable[[Any], Any]
    new: Callable[[Any], Any]
    setup: Callable[[], Any] | None = None
    heavy: bool = False
    same: Callable[[Any, Any], bool] | None = None


def measure(fn: Callable[[Any], Any], setup: Callable[[], Any] | None, repeat: int) -> tuple[float, int, Any]:
    """``repeat`` 번 시간을 재고(최소), 한 번 더 tracemalloc 으로 피크를 잰다.

    Args:
        fn: 잴 호출.
        setup: 실행마다 입력을 만드는 함수 또는 ``None``.
        repeat: 시간 측정 횟수(1 이상).

    Returns:
        (최소 시간 초, tracemalloc 피크 바이트, tracemalloc 실행의 반환값).
    """
    best = math.inf
    for _ in range(max(1, repeat)):
        arg = setup() if setup else None
        gc.collect()
        t0 = time.perf_counter()
        out = fn(arg)
        best = min(best, time.perf_counter() - t0)
        del out, arg
    arg = setup() if setup else None
    gc.collect()
    tracemalloc.start()
    try:
        out = fn(arg)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return best, peak, out


def _assert_same(a: Any, b: Any) -> None:
    """정확 일치 단언 — 프레임·시리즈는 ``check_exact``, 배열은 dtype·모양·값(NaN 자리 포함)."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_exact=True)
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b)
        for x, y in zip(a, b):
            _assert_same(x, y)
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b)
        for k in a:
            _assert_same(a[k], b[k])
    else:
        assert a == b


def same(a: Any, b: Any) -> bool:
    """두 결과가 정확히 같은가(:func:`_assert_same`)."""
    try:
        _assert_same(a, b)
    except AssertionError:
        return False
    return True


def run_case(c: Case, args: argparse.Namespace) -> None:
    """한 줄을 재고 바로 찍는다(긴 실행 중에도 앞 결과가 로그에 남게)."""
    repeat = args.heavy_repeat if c.heavy else args.repeat
    log(f"{c.item} {c.case}: old ...")
    t_old, m_old, out_old = measure(c.old, c.setup, repeat)
    log(f"{c.item} {c.case}: new ...")
    t_new, m_new, out_new = measure(c.new, c.setup, repeat)
    equal = (c.same or same)(out_old, out_new)
    del out_old, out_new
    gc.collect()
    speed = t_old / t_new if t_new > 0 else math.inf
    mem = m_old / m_new if m_new > 0 else math.inf
    print(f"| {c.item} | {c.case} | {c.rows} | {t_old:.2f} | {t_new:.2f} | {speed:.1f}x | "
          f"{m_old / MIB:.1f} | {m_new / MIB:.1f} | {mem:.1f}x | {'yes' if equal else '**NO**'} |", flush=True)


def log(msg: str) -> None:
    """진행 상황을 stderr 로(표와 섞이지 않게)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# --- 결정적 합성 입력 -----------------------------------------------------------


def trading_days(n: int) -> list[str]:
    """2014-01-02 부터 영업일 ``n`` 개(``YYYY-MM-DD``) — 애프터마켓 오염일(2026-09-14) 훨씬 전이다."""
    return pd.bdate_range("2014-01-02", periods=n).strftime("%Y-%m-%d").tolist()


def stock_codes(n: int) -> list[str]:
    """6자리 종목 코드 ``n`` 개. 첫 코드는 pairs 의 달력 종목(005930)이다."""
    return [CALENDAR_CODE] + [f"{100000 + i:06d}" for i in range(1, n)]


@cache
def price_frame(n_codes: int, n_days: int) -> pd.DataFrame:
    """종목 × 거래일 롱 일봉(code·date 정렬) — 부호 붙은 종가(키움 표시), 드문 결측, 로그정규 거래대금."""
    rng = np.random.default_rng(27)
    codes, days = stock_codes(n_codes), trading_days(n_days)
    close = 10000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_codes, n_days)), axis=1))
    close = np.round(close) * np.where(rng.random((n_codes, n_days)) < 0.3, -1.0, 1.0)
    close[rng.random((n_codes, n_days)) < 0.001] = np.nan
    tv = np.round(rng.lognormal(7.0, 1.5, size=(n_codes, n_days)))
    tv[rng.random((n_codes, n_days)) < 0.001] = np.nan
    return pd.DataFrame({
        "code": np.repeat(np.asarray(codes, dtype=object), n_days),
        "date": np.tile(np.asarray(days, dtype=object), n_codes),
        "close": close.ravel(),
        "trade_value": tv.ravel(),
    })


@cache
def earnings_frame(n_codes: int, n_quarters: int = 44) -> pd.DataFrame:
    """종목 × 분기 실적 — avail = 분기말 + 45일(Q4 는 90일) + 0~20일, 같은 날 두 분기(동률) 2%, yoy 결측 1%.

    ``knowledge_date`` 는 ``avail_date`` 와 같다(평범한 행). 정정은 :func:`restated_earnings` 가 더한다.
    """
    rng = np.random.default_rng(11)
    codes = stock_codes(n_codes)
    q_ends = pd.date_range("2012-03-31", periods=n_quarters, freq=pd.offsets.QuarterEnd())
    labels = np.asarray([f"{d.year}Q{(d.month - 1) // 3 + 1}" for d in q_ends], dtype=object)
    n = n_codes * n_quarters
    q_end = np.tile(q_ends.to_numpy(), n_codes)
    lag = np.where(np.tile(q_ends.month.to_numpy() == 12, n_codes), 90, 45) + rng.integers(0, 21, size=n)
    avail = (pd.DatetimeIndex(q_end) + pd.to_timedelta(lag, unit="D")).to_numpy().copy()  # pandas 3 CoW: 읽기 전용 뷰
    tie = np.flatnonzero(rng.random(n) < 0.02)
    tie = tie[(tie + 1) % n_quarters != 0]          # 같은 종목의 다음 분기와 같은 날
    avail[tie] = avail[tie + 1]
    avail_s = pd.DatetimeIndex(avail).strftime("%Y%m%d").to_numpy(dtype=object)
    yoy = rng.normal(0.05, 0.4, size=n)
    yoy[rng.random(n) < 0.01] = np.nan
    return pd.DataFrame({
        "code": np.repeat(np.asarray(codes, dtype=object), n_quarters),
        "period": np.tile(labels, n_codes),
        "avail_date": avail_s,
        KN: avail_s.copy(),
        "yoy": yoy,
        "netinc": np.round(rng.normal(100.0, 60.0, size=n), 1),
    })


@cache
def restated_earnings(n_codes: int, n_restated: int = 12, n_late: int = 3) -> pd.DataFrame:
    """:func:`earnings_frame` + 정정본(서로 다른 종목 ``n_restated`` 개, 6개 정정일) + 늦게 수집된 단일 버전.

    정정 경로는 버전이 바뀌는 날마다 구간을 나눈다. 구간 수 = 서로 다른 정정 관련 날짜 수 + 1 이라, 이 수를
    작게 둬야 옛 구현(구간 × 종목 merge_asof)이 몇 분 안에 끝난다.
    """
    rng = np.random.default_rng(13)
    base = earnings_frame(n_codes).copy()
    avail = pd.to_datetime(base["avail_date"], format="%Y%m%d")
    know_days = pd.to_datetime(["2020-03-02", "2020-09-01", "2021-03-02", "2021-09-01", "2022-03-02", "2022-09-01"])
    # 2016~2019 에 공시된 행 중 서로 다른 종목에서 고른다.
    pool = base.index[((avail >= "2016-01-01") & (avail < "2020-01-01")).to_numpy()].to_numpy()
    first_per_code = pd.Series(pool, index=base.loc[pool, "code"].to_numpy()).groupby(level=0).first().to_numpy()
    picked = rng.choice(first_per_code, size=min(n_restated + n_late, len(first_per_code)), replace=False)
    restated, late = picked[:n_restated], picked[n_restated:]
    fixes = base.loc[restated].copy()
    fixes[KN] = pd.DatetimeIndex(rng.choice(know_days, size=len(fixes))).strftime("%Y%m%d").to_numpy(dtype=object)
    fixes["yoy"] = fixes["yoy"] + 0.1
    base.loc[late, KN] = (avail.loc[late] + pd.Timedelta(days=30)).dt.strftime("%Y%m%d").to_numpy(dtype=object)
    return pd.concat([base, fixes], ignore_index=True)


@cache
def market_cap_frame(n_codes: int, n_days: int) -> pd.DataFrame:
    """종목 × 거래일 시가총액(양수, 드물게 0)."""
    rng = np.random.default_rng(17)
    codes, days = stock_codes(n_codes), trading_days(n_days)
    cap = 1e5 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_codes, n_days)), axis=1))
    cap[rng.random((n_codes, n_days)) < 0.0005] = 0.0
    return pd.DataFrame({
        "code": np.repeat(np.asarray(codes, dtype=object), n_days),
        "date": np.tile(np.asarray(days, dtype=object), n_codes),
        "market_cap": cap.ravel(),
    })


def build_bars_db(path: Path, n_codes: int, n_days: int) -> int:
    """sqlite 파일에 ``daily_bars`` 를 채운다(storage 정문의 ``_upsert``). 5% 종목은 가운데에서 2:1 분할.

    Returns:
        넣은 행 수.
    """
    rng = np.random.default_rng(19)
    codes, days = stock_codes(n_codes), trading_days(n_days)
    close = np.round(10000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(n_codes, n_days)), axis=1)))
    volume = rng.integers(1_000, 1_000_000, size=(n_codes, n_days)).astype(float)
    split = rng.random(n_codes) < 0.05
    close[split, : n_days // 2] *= 2.0
    volume[split, : n_days // 2] /= 2.0
    frame = pd.DataFrame({
        "code": np.repeat(np.asarray(codes, dtype=object), n_days),
        "date": np.tile(np.asarray(days, dtype=object), n_codes),
        "open": (close * 0.995).round().ravel(),
        "high": (close * 1.01).round().ravel(),
        "low": (close * 0.99).round().ravel(),
        "close": close.ravel(),
        "volume": np.round(volume).ravel(),
        "trade_value": np.round(close * volume / 1e6).ravel(),
        "source": "kiwoom",
    })
    con = storage.connect(str(path))  # sqlite 파일 — readonly 는 Postgres 에만 걸린다(쓰기 세션 목록에 안 오른다)
    try:
        return storage._upsert(con, "daily_bars", [*DAILY_BAR_COLUMNS, "source"],
                               frame.itertuples(index=False, name=None), n=len(frame))
    finally:
        con.close()


def dump_digest(path: Path) -> str:
    """sqlite 파일 전체 SQL 덤프(``iterdump`` — 행 순서 포함)의 SHA-256."""
    con = sqlite3.connect(path)
    try:
        h = hashlib.sha256()
        for line in con.iterdump():
            h.update(line.encode())
            h.update(b"\n")
        return h.hexdigest()
    finally:
        con.close()


# --- 항목 ------------------------------------------------------------------------


def cases_m11(ref: ModuleType, a: argparse.Namespace) -> list[Case]:
    """M11 — 종목별 merge_asof 루프(+ 구간마다 부분집합 재생성) 대 merge_asof(by=...) 한 번."""
    days = trading_days(a.days)
    ea = earnings_frame(a.codes)
    out = [Case("M11", "earnings_yoy_panel, no restatements", f"{a.codes:,} codes x {a.days:,} days, "
                f"{len(ea):,} filings",
                old=lambda _: ref._old_earnings_yoy_panel(ea, days),
                new=lambda _: earnings_yoy_panel(ea, days), heavy=True)]
    bt = restated_earnings(a.bt_codes)
    out.append(Case("M11", "earnings_yoy_panel, bitemporal (knowledge_date)",
                    f"{a.bt_codes:,} codes x {a.days:,} days, {len(bt):,} filings",
                    old=lambda _: ref._old_earnings_yoy_panel(bt, days, knowledge_col=KN, tie_col="period"),
                    new=lambda _: earnings_yoy_panel(bt, days, knowledge_col=KN, tie_col="period"), heavy=True))
    return out


def cases_m12(ref: ModuleType, a: argparse.Namespace, tmp: Path) -> list[Case]:
    """M12 — 재구축: 튜플 리스트를 만든 뒤 upsert 대 itertuples 를 흘려 보내기(sqlite 임시 파일)."""
    base = tmp / "bars.sqlite"
    log(f"M12: building {a.m12_codes * a.days:,}-row daily_bars in {base}")
    n_rows = build_bars_db(base, a.m12_codes, a.days)
    counter = iter(range(1_000_000))

    def fresh_db() -> Path:
        dst = tmp / f"rebuild_{next(counter)}.sqlite"
        shutil.copyfile(base, dst)
        return dst

    def run(rebuild: Callable[..., int]) -> Callable[[Path], tuple[int, Path]]:
        def call(path: Path) -> tuple[int, Path]:
            con = storage.connect(str(path))
            try:
                return rebuild(con), path
            finally:
                con.close()
        return call

    def same_db(x: tuple[int, Path], y: tuple[int, Path]) -> bool:
        return x[0] == y[0] and dump_digest(x[1]) == dump_digest(y[1])

    return [Case("M12", "rebuild_adjusted_table (read + adjust + upsert)",
                 f"{n_rows:,} rows (prod 5.7M; scaled)",
                 old=run(ref._old_rebuild_adjusted_table), new=run(rebuild_adjusted_table),
                 setup=fresh_db, heavy=True, same=same_db)]


def cases_m13(ref: ModuleType, a: argparse.Namespace) -> list[Case]:
    """M13 — sw-pead main: YoY 패널 두 번(백테스트용 + combined_signal 안) 대 한 번 만들어 넘기기."""
    days = trading_days(a.days)
    ea = earnings_frame(a.m13_codes)
    mc = market_cap_frame(a.m13_codes, a.days)

    def old(_: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        yoy = earnings_yoy_panel(ea.dropna(subset=["yoy"]), days)
        return yoy, ref._old_combined_signal(ea, mc, days)

    def new(_: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        yoy = earnings_yoy_panel(ea.dropna(subset=["yoy"]), days)
        return yoy, combined_signal(ea, mc, days, yoy=yoy)

    return [Case("M13", "YoY panel + combined_signal (sw-pead main)",
                 f"{a.m13_codes:,} codes x {a.days:,} days", old=old, new=new, heavy=True)]


def cases_m14(ref: ModuleType, a: argparse.Namespace) -> list[Case]:
    """M14 — 종목별 람다 transform 대 groupby().rolling()."""
    prices = price_frame(a.codes, a.days)
    rows = f"{len(prices):,} rows ({a.codes:,} x {a.days:,})"
    return [
        Case("M14", "realized_vol_panel (window 20)", rows,
             old=lambda _: ref._old_realized_vol_panel(prices), new=lambda _: realized_vol_panel(prices),
             heavy=True),
        Case("M14", "universe_market_return (adv_floor 1000)", rows,
             old=lambda _: ref._old_universe_market_return(prices, adv_floor=1000.0),
             new=lambda _: universe_market_return(prices, adv_floor=1000.0), heavy=True),
    ]


def cases_m15(a: argparse.Namespace) -> list[Case]:
    """M15 — 폐지 종목 검사의 코드 집합: 전 행 astype(str) 대 중복 제거 뒤 변환(storage 의 옛·새 식 그대로)."""
    code = price_frame(a.codes, a.days)["code"]
    expected = set(stock_codes(a.codes)[::60]) | {"999999"}
    return [Case("M15", "delisted-code set from code column", f"{len(code):,} rows",
                 old=lambda _: expected & set(code.astype(str)),
                 new=lambda _: expected & set(code.drop_duplicates().astype(str)))]


def cases_l15(ref: ModuleType, a: argparse.Namespace, tmp: Path) -> list[Case]:
    """L15 — yoy_panels 피벗 두 번 대 한 번, 행마다 open 대 파일당 한 번, 행마다 date 객체 대 고유 날짜만."""
    days = trading_days(a.days)
    panel = earnings_yoy_panel(earnings_frame(a.m13_codes), days)
    panel_codes = sorted(panel["code"].unique())
    out = [Case("L15", "yoy_panels (yoy + age_days pivots)", f"{len(panel):,} rows",
                old=lambda _: ref._old_yoy_panels(panel, panel_codes, days),
                new=lambda _: yoy_panels(panel, panel_codes, days), heavy=True)]

    rows = [{"key": f"{i:08d}|{CALENDAR_CODE}|2024-01-02", "input_hash": hashlib.sha256(str(i).encode()).hexdigest(),
             "v2": {"direction": i % 3 - 1, "score": 0.25 * (i % 5), "reason": "기관 순매수 지속, 실적 상향"}}
            for i in range(a.jsonl_rows)]
    counter = iter(range(1_000_000))

    def fresh_path() -> Path:
        return tmp / f"jsonl_{next(counter)}" / "cache.jsonl"

    def old_append(path: Path) -> Path:
        for r in rows:
            ref._old_append(path, r)
        return path

    def new_append(path: Path) -> Path:
        append_jsonl(path, rows)
        return path

    out.append(Case("L15", "judge cache append (mkdir+open per row vs once)", f"{len(rows):,} rows",
                    old=old_append, new=new_append, setup=fresh_path,
                    same=lambda x, y: x.read_bytes() == y.read_bytes()))

    pr = price_frame(a.codes, a.days)[["code", "date", "trade_value"]]
    lo, hi = dt.date.fromisoformat(days[-30]), dt.date.fromisoformat(days[-1])
    out.append(Case("L15", "pairs prices_by_day (30-day window)", f"{len(pr):,} rows",
                    old=lambda p: ref._old_prices_by_day(p, lo, hi), new=lambda p: prices_by_day(p, lo, hi),
                    setup=lambda: pr.copy(deep=False), heavy=True))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(ITEMS), help="쉼표로 고른 항목(기본 전부): " + ",".join(ITEMS))
    ap.add_argument("--scale", type=float, default=1.0, help="모든 종목 수에 곱한다(기본 1.0)")
    ap.add_argument("--codes", type=int, default=3000, help="패널 종목 수(M11·M14·M15·L15)")
    ap.add_argument("--days", type=int, default=2500, help="거래일 수")
    ap.add_argument("--bt-codes", type=int, default=300, help="M11 정정공시 경로 종목 수")
    ap.add_argument("--m12-codes", type=int, default=400, help="M12 재구축 종목 수(× --days 행)")
    ap.add_argument("--m13-codes", type=int, default=1000, help="M13·L15 yoy_panels 종목 수")
    ap.add_argument("--jsonl-rows", type=int, default=50_000, help="L15 JSONL 행 수")
    ap.add_argument("--repeat", type=int, default=3, help="가벼운 항목의 시간 측정 횟수(최소값을 쓴다)")
    ap.add_argument("--heavy-repeat", type=int, default=1, help="무거운 항목의 시간 측정 횟수")
    a = ap.parse_args(argv)
    for name in ("codes", "bt_codes", "m12_codes", "m13_codes"):
        setattr(a, name, max(2, round(getattr(a, name) * a.scale)))
    a.jsonl_rows = max(1, round(a.jsonl_rows * a.scale))
    only = {s.strip().upper() for s in a.only.split(",") if s.strip()}
    unknown = only - set(ITEMS)
    if unknown:
        ap.error(f"unknown items: {sorted(unknown)}")

    ref = load_reference()
    str_dtype = pd.Series(["x"]).dtype
    print(f"python {platform.python_version()} · pandas {pd.__version__} · numpy {np.__version__} · "
          f"{platform.platform()} · cpus {os.cpu_count()} · string dtype {str_dtype!r} "
          f"(storage {getattr(str_dtype, 'storage', 'object')})")
    print(f"old = tests/test_perf_equivalence.py `_old_*` (2a41543 for M11-M15, df2beef for L15); new = this tree. "
          f"time = best of {a.repeat} (heavy rows: {a.heavy_repeat}) untraced runs; "
          "peak = tracemalloc peak during one extra call (inputs excluded, output included; "
          "sqlite C heap and pyarrow buffers not traced).")
    print()
    print("| item | case | input | old s | new s | speedup | old peak MiB | new peak MiB | mem ratio | identical |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---|", flush=True)

    started = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="bench_hot_paths_"))
    try:
        builders: dict[str, Callable[[], list[Case]]] = {
            "M11": lambda: cases_m11(ref, a),
            "M12": lambda: cases_m12(ref, a, tmp),
            "M13": lambda: cases_m13(ref, a),
            "M14": lambda: cases_m14(ref, a),
            "M15": lambda: cases_m15(a),
            "L15": lambda: cases_l15(ref, a, tmp),
        }
        for item in ITEMS:
            if item not in only:
                continue
            log(f"{item}: preparing inputs")
            for c in builders[item]():
                run_case(c, a)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    print(f"total wall time {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
