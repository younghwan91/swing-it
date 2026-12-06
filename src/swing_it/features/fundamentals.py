"""Fundamental (실적) features from DART quarterly filings, lookahead-safe.

The one validated alpha in this project is post-earnings-announcement drift
(PEAD): rank stocks by year-over-year net-income growth and hold a low-turnover
dollar-neutral book. See :mod:`swing_it.strategies.pead`.

The critical correctness property here is **no look-ahead**: a quarter's YoY
figure may only be used on/after its ``avail_date`` (the day the filing became
public = quarter-end + a filing lag, ~45 days for quarterly / ~90 for annual).
:func:`earnings_yoy_panel` enforces this with a backward as-of join: for each
trading date it attaches, per code, the most recent YoY whose ``avail_date`` is
on or before that date.

Pure DataFrame in → DataFrame out, consistent with the rest of this package —
no DB connection, no network. Callers load the raw DART rows (see
``swing_it.collectors.dart_earnings``) and the trading calendar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Filing lag in calendar days from period-end to public availability.
# Korean quarterly reports file within ~45 days; annual within ~90.
QUARTER_LAG_DAYS = 45
ANNUAL_LAG_DAYS = 90


def available_date(period_end: pd.Timestamp | str, *, is_annual: bool) -> pd.Timestamp:
    """The date a report for ``period_end`` becomes publicly usable (no look-ahead).

    Args:
        period_end: Quarter/annual period-end date.
        is_annual: Annual reports get the longer :data:`ANNUAL_LAG_DAYS` lag;
            quarterly/half-year reports get :data:`QUARTER_LAG_DAYS`.

    Returns:
        ``period_end`` plus the appropriate filing lag, as a Timestamp.
    """
    lag = ANNUAL_LAG_DAYS if is_annual else QUARTER_LAG_DAYS
    return pd.Timestamp(period_end) + pd.Timedelta(days=lag)


def _asof_yoy(ea: pd.DataFrame, dates: pd.Series, value_col: str) -> pd.DataFrame:
    """code 별 backward as-of 조인 — (code, date, yoy, age_days) 롱 프레임.

    종목마다 ``merge_asof`` 를 부르던 루프(:func:`_asof_yoy_per_code`, 종목 3천 개면 3천 번)를
    ``merge_asof(by=...)`` 한 번으로 바꿨다(#27 M11). 결과는 루프와 값·dtype·행 순서까지 같다 —
    ``tests/test_perf_equivalence.py`` 가 옛 구현과 ``check_exact=True`` 로 맞댄다. 같다는 근거:

    * 종목 순서 = ``groupby(sort=False)`` 의 첫 등장 순서 = ``factorize`` 순서.
    * 동률(같은 ``_avail`` 두 행)은 둘 다 오른쪽 프레임의 **나중 행**을 고른다. ``by`` 는 종목별 해시에
      마지막 위치를 덮어쓰고, 종목 안의 행 순서는 ``groupby`` 부분집합과 같다(``ea`` 순서 그대로).
    * 왼쪽은 날짜 우선(``merge_asof`` 는 정렬된 왼쪽을 요구한다)으로 만들고, 끝에 종목 우선으로 되돌린다.
    * ``yoy``·``age_days`` 의 dtype — 루프는 종목마다 맞는 값이 없을 때만 NaN 으로 올림(int→float)하고 concat 이
      하나라도 올림됐으면 올린다. 한 번의 조인도 맞지 않는 행이 하나라도 있으면 올린다. 같은 규칙이다.
    * ``code`` dtype — 루프는 종목 문자열 스칼라를 대입했다. 같은 대입으로 dtype 을 얻어 그대로 쓴다.

    위 근거가 성립하지 않는 입력(문자열이 아닌 종목 코드, 빈 날짜, 정렬 안 된 키, 이름이 겹치는 열)은
    루프로 돌린다.

    Args:
        ea: ``code``·``_avail``(datetime)·``value_col`` 열을 가진, ``_avail`` 순으로 정렬된 실적 행.
        dates: 패널 날짜(datetime, 정렬).
        value_col: as-of 로 붙일 값 열.

    Returns:
        ``code``·``date``·``yoy``·``age_days`` 롱 프레임. ``ea`` 가 비면 열만 있는 빈 프레임.
    """
    has_code = ea["code"].notna()
    code_ids, uniques = ea.loc[has_code, "code"].factorize()
    keys = list(uniques)
    if not keys:
        return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
    if not _asof_vectorizable(ea, dates, value_col, keys):
        return _asof_yoy_per_code(ea, dates, value_col)

    n_codes, n_dates = len(keys), len(dates)
    left = pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), n_codes),
        "_cid": np.tile(np.arange(n_codes, dtype=np.int64), n_dates),
    })
    right = ea.loc[has_code, ["_avail", value_col]].rename(columns={value_col: "yoy"}).reset_index(drop=True)
    right["_cid"] = np.asarray(code_ids, dtype=np.int64)
    merged = pd.merge_asof(left, right, left_on="date", right_on="_avail", by="_cid", direction="backward")
    # 날짜 우선(행 = 날짜 i × 종목 수 + 종목 j) → 종목 우선(행 = 종목 j × 날짜 수 + 날짜 i).
    order = np.arange(n_dates * n_codes).reshape(n_dates, n_codes).T.ravel()
    merged = merged.take(order).reset_index(drop=True)
    code_values = np.asarray(keys, dtype=object)[np.repeat(np.arange(n_codes), n_dates)]
    merged["code"] = pd.Series(code_values, dtype=_scalar_column_dtype(keys[0]))
    merged["age_days"] = (merged["date"] - merged["_avail"]).dt.days
    return merged[["code", "date", "yoy", "age_days"]]


def _asof_vectorizable(ea: pd.DataFrame, dates: pd.Series, value_col: str, keys: list) -> bool:
    """:func:`_asof_yoy` 의 한 번 조인이 종목별 루프와 같다고 구성으로 보장되는 입력인가.

    Args:
        ea: :func:`_asof_yoy` 의 실적 행.
        dates: :func:`_asof_yoy` 의 패널 날짜.
        value_col: 값 열 이름.
        keys: ``ea`` 의 종목 코드(결측 제외, 첫 등장 순).

    Returns:
        종목 코드가 전부 ``str`` 이고(문자열 또는 object 열), 날짜가 비지 않은 정렬된 datetime64 이고,
        ``_avail`` 이 정렬돼 있고, 값 열 이름이 내부 열과 겹치지 않으면 True.
    """
    code_dtype = ea["code"].dtype
    if not (isinstance(code_dtype, pd.StringDtype) or pd.api.types.is_object_dtype(code_dtype)):
        return False
    if not all(type(k) is str for k in keys):
        return False
    if len(dates) == 0 or not (isinstance(dates.dtype, np.dtype) and dates.dtype.kind == "M"):
        return False
    if not (dates.is_monotonic_increasing and ea["_avail"].is_monotonic_increasing):
        return False
    return value_col != "_avail" and (value_col == "yoy" or "yoy" not in ea.columns)


def _scalar_column_dtype(value: object) -> object:
    """스칼라 하나를 프레임 열에 대입했을 때 pandas 가 고르는 dtype(종목별 루프의 ``merged["code"] = code``).

    Args:
        value: 대입할 스칼라.

    Returns:
        그 열의 dtype(pandas 3 의 ``str`` 이면 ``StringDtype``, pandas 2 면 ``object``).
    """
    probe = pd.DataFrame(index=range(1))
    probe["code"] = value
    return probe["code"].dtype


def _asof_yoy_per_code(ea: pd.DataFrame, dates: pd.Series, value_col: str) -> pd.DataFrame:
    """종목별 ``merge_asof`` 루프 — :func:`_asof_yoy` 의 옛 구현이자, 벡터화 조건 밖 입력의 경로.

    Args:
        ea: :func:`_asof_yoy` 와 같다.
        dates: :func:`_asof_yoy` 와 같다.
        value_col: :func:`_asof_yoy` 와 같다.

    Returns:
        :func:`_asof_yoy` 와 같은 롱 프레임.
    """
    frames: list[pd.DataFrame] = []
    right_template = pd.DataFrame({"date": dates})
    for code, g in ea.groupby("code", sort=False):
        merged = pd.merge_asof(
            right_template, g.rename(columns={value_col: "yoy"})[["_avail", "yoy"]],
            left_on="date", right_on="_avail", direction="backward",
        )
        merged["code"] = code
        merged["age_days"] = (merged["date"] - merged["_avail"]).dt.days
        frames.append(merged[["code", "date", "yoy", "age_days"]])
    if not frames:
        return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
    return pd.concat(frames, ignore_index=True)


def _ymd(col: pd.Series) -> pd.Series:
    """``YYYYMMDD``·``YYYY-MM-DD`` (문자열·날짜 객체) 열 → datetime. 결측(``None``·NaN·NaT)은 NaT.

    ``astype(str)`` 은 DB 의 NULL 을 ``"None"`` 글자로 바꿔 ``to_datetime(format=…)`` 이 ``ValueError`` 로
    죽었다 — 바로 다음의 ``dropna`` 가 거를 기회가 없었다(#26 M10). 결측만 가리고 나머지 값은 예전과 같은
    문자열로 파싱하므로, 결측이 없는 입력의 결과는 그대로다. 형식이 틀린 값은 여전히 ``ValueError`` 다.

    Args:
        col: 날짜 열.

    Returns:
        같은 인덱스의 datetime 열.
    """
    return pd.to_datetime(col.astype(str).str.replace("-", "").where(col.notna()), format="%Y%m%d")


def earnings_yoy_panel(
    earnings: pd.DataFrame,
    trading_dates: list[str],
    *,
    avail_col: str = "avail_date",
    value_col: str = "yoy",
    knowledge_col: str | None = None,
    key_cols: tuple[str, ...] = ("code", "period"),
    tie_col: str | None = None,
) -> pd.DataFrame:
    """Build a lookahead-safe (code × date) panel of the latest available YoY.

    For each ``code`` and each trading date, selects the most recent earnings
    row whose ``avail_col`` is on or before that date (a backward as-of join),
    so a figure is never used before it was public.

    Args:
        earnings: One row per (code, filing) with columns ``code``, ``avail_col``
            (date the filing became public), and ``value_col`` (the signal, e.g.
            net-income YoY growth). ``avail_col`` may be ``YYYYMMDD`` or
            ``YYYY-MM-DD`` — both are normalized to datetime.
        trading_dates: Sorted trading dates (``YYYY-MM-DD``) to build the panel
            over — typically ``sorted(daily_bars["date"].unique())``.
        avail_col: Availability-date column name.
        value_col: Signal column name to forward-fill from each filing.
        knowledge_col: 정정공시 버전 컬럼(보통 ``knowledge_date``). 주면 **이중
            시간축(bitemporal)** 으로 판단한다 — 어느 분기가 공시됐나(``avail_col``)와
            그 분기의 어느 버전을 그때 알고 있었나(``knowledge_col``)는 서로 독립인
            축이라, 하나의 스칼라 as-of 로는 표현되지 않는다.

            생략하면 기존 동작 그대로다(입력에 버전이 하나뿐이라고 가정). 발표 수치와
            ``tests/test_parity_pead.py`` 가 그 경로에 고정돼 있다.
        key_cols: 버전을 묶는 키. ``knowledge_col`` 을 줄 때만 쓰인다.
        tie_col: 같은 종목의 두 행이 같은 날 알려졌을 때 이 열이 큰 행을 쓴다(보통 ``period``). 생략하면 기존 동작 —
            동률의 승자가 불안정 정렬에 달려 입력 길이·순서에 따라 바뀐다(ML 예측 정정 ML-2). 패리티에 묶인 PEAD 경로를
            바꾸지 않으려고 기본값을 그대로 뒀다.

    Returns:
        Long DataFrame with columns ``code``, ``date`` (from ``trading_dates``),
        ``yoy`` (latest available value, ``NaN`` before a code's first filing),
        and ``age_days`` (calendar days since that filing became available — the
        PEAD "freshness", used to isolate the post-announcement drift window).

    Note:
        **왜 ``max(avail, knowledge)`` 로 정렬하면 안 되는가.** 그러면 "2024Q4를 이미
        아는 상태에서 2020Q1이 정정된" 경우 정정본의 valid_from 이 더 커서, 옛 분기를
        최신 신호로 집는다. 그래서 버전이 바뀌는 시점으로 타임라인을 쪼개고, 각 구간
        안에서는 그때 알던 스냅샷으로 기존 as-of 조인을 돌린다. 정정이 없으면 구간이
        하나뿐이라 기존 경로와 완전히 동일하다.
    """
    dates = pd.to_datetime(pd.Series(sorted(trading_dates), name="date"))

    cols = ["code", avail_col, value_col]
    if knowledge_col is not None:
        cols += [c for c in (*key_cols, knowledge_col) if c not in cols]
    if tie_col is not None and tie_col not in cols:
        cols.append(tie_col)

    def by_avail(frame: pd.DataFrame) -> pd.DataFrame:
        """``_avail`` 순 정렬. ``tie_col`` 이 있으면 같은 날은 그 열 오름차순(안정 정렬)."""
        if tie_col is None:
            return frame.sort_values("_avail")
        return frame.sort_values(["_avail", tie_col], kind="stable")

    ea = earnings[cols].copy()
    ea["_avail"] = _ymd(ea[avail_col])
    ea = by_avail(ea.dropna(subset=["_avail", value_col]))

    if knowledge_col is None:
        out = _asof_yoy(ea, dates, value_col)
        if not out.empty:
            out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        return out

    ea["_know"] = _ymd(ea[knowledge_col])
    ea = ea.dropna(subset=["_know"])
    # 이 행을 실제로 쓸 수 있게 된 날. 늦게 수집된 공시(_know > _avail)도 여기서 걸린다.
    ea["_valid_from"] = ea[["_avail", "_know"]].max(axis=1)

    keys = list(key_cols)
    n_versions = ea.groupby(keys, sort=False)["_know"].transform("size")
    # "평범한" 행 = 버전이 하나뿐이고 공시일에 알게 된 것. 이런 행만 있으면 knowledge
    # 제약이 avail 제약에 포함되므로 구간을 쪼갤 이유가 없다.
    plain = (n_versions == 1) & (ea["_know"] <= ea["_avail"])
    events = sorted(ea.loc[~plain, "_valid_from"].unique())

    if not events:
        out = _asof_yoy(ea, dates, value_col)
        if not out.empty:
            out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        return out

    bounds = [dates.min()] + [e for e in events if dates.min() < e <= dates.max()]
    # 두 부분집합은 구간과 무관하다 — 구간마다 불리언 인덱싱으로 다시 복사하지 않고 한 번만 만든다.
    plain_rows = ea[plain]
    versioned_rows = ea[~plain]
    frames = []
    for i, lo in enumerate(bounds):
        hi = bounds[i + 1] if i + 1 < len(bounds) else None
        seg = dates[(dates >= lo) & ((dates < hi) if hi is not None else True)]
        if seg.empty:
            continue
        # 구간 안에서 버전 선택이 필요한 건 **버전이 여럿이거나 늦게 수집된 키**뿐이다.
        # 평범한 행은 _know == _avail 이라 버전 제약이 분기 제약과 같으므로, 구간 시작
        # 시점으로 거르면 구간 *안에서* 공시되는 최신 분기까지 잘려나간다 — 정정 하나가
        # 무관한 과거 날짜의 값을 바꿔버린다(실측으로 잡음). 그래서 평범한 행은 전부
        # 넘기고 날짜별 게이팅은 아래 merge_asof 에 맡긴다.
        versioned = versioned_rows[versioned_rows["_know"] <= seg.iloc[0]]
        if not versioned.empty:
            versioned = versioned.sort_values("_know").drop_duplicates(subset=keys, keep="last")
        known = pd.concat([plain_rows, versioned], ignore_index=True)
        seg = seg.reset_index(drop=True)
        if known.empty:
            # 아직 아무 공시도 모르는 구간. 행을 빼면 안 된다 — 기본 경로는 첫 공시
            # 이전 날짜에도 yoy=NaN 행을 남기고, 하류 패널이 그 자리를 기대한다.
            frames.append(pd.DataFrame({
                "code": np.repeat(ea["code"].unique(), len(seg)),
                "date": np.tile(seg.to_numpy(), ea["code"].nunique()),
                "yoy": np.nan, "age_days": np.nan,
            }))
            continue
        frames.append(_asof_yoy(by_avail(known), seg, value_col))

    if not frames:
        return pd.DataFrame(columns=["code", "date", "yoy", "age_days"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


def earnings_yield_panel(
    annual_earnings: pd.DataFrame,
    market_cap: pd.DataFrame,
    *,
    avail_col: str = "avail_date",
    earnings_col: str = "netinc",
) -> pd.DataFrame:
    """Lookahead-safe (code × date) earnings yield E/P = annual net income / market cap.

    A value factor that complements PEAD (earnings *growth*): it is strongly and
    persistently predictive on its own (4/4 regime buckets in validation) and,
    blended in at a modest weight via :func:`blend_rank`, lifts the combined
    signal's regime persistence without hurting net Sharpe. Uses **annual** net
    income (full-year, filed ~90 days after year-end) so the figure is stable and
    the ``avail_date`` lag is honest.

    Args:
        annual_earnings: One row per (code, fiscal year) with ``code``,
            ``avail_col`` (public date), and ``earnings_col`` (annual net income).
        market_cap: Long ``code``/``date``/``market_cap`` panel (e.g. price ×
            shares-outstanding as-of). Provides the denominator per trading date.
        avail_col: Availability-date column on ``annual_earnings``.
        earnings_col: Annual net-income column on ``annual_earnings``.

    Returns:
        Long ``code``/``date``/``ep`` DataFrame: the latest available annual net
        income (as of each date, no look-ahead) divided by that date's market
        cap. ``NaN`` where earnings or a positive market cap is unavailable.
    """
    dates = sorted(market_cap["date"].astype(str).unique())
    ni = earnings_yoy_panel(
        annual_earnings, dates, avail_col=avail_col, value_col=earnings_col,
    ).rename(columns={"yoy": "netinc"})[["code", "date", "netinc"]]
    mc = market_cap[["code", "date", "market_cap"]].copy()
    mc["date"] = mc["date"].astype(str)
    out = ni.merge(mc, on=["code", "date"], how="inner")
    cap = out["market_cap"].where(out["market_cap"] > 0)
    out["ep"] = out["netinc"] / cap
    return out[["code", "date", "ep"]]


def blend_rank(panels: list[pd.DataFrame], weights: list[float], *, value_cols: list[str]) -> pd.DataFrame:
    """Blend several signal panels into one via per-date cross-sectional rank.

    Each panel is percentile-ranked within each date (so incomparable raw scales
    — growth ratio vs earnings yield — combine fairly), then the ranks are mixed
    by ``weights``. This is how PEAD (growth) and E/P (value) are combined.

    Args:
        panels: Long ``code``/``date``/value DataFrames, one per signal.
        weights: Mixing weights (need not sum to 1; relative scale is what matters).
        value_cols: The value column name in each corresponding panel.

    Returns:
        Long ``code``/``date``/``signal`` DataFrame of the weighted rank blend,
        over the union of (code, date) present in any panel.

    Raises:
        AssertionError: If ``panels`` is empty.
    """
    merged: pd.DataFrame | None = None
    for i, (panel, col) in enumerate(zip(panels, value_cols)):
        p = panel[["code", "date", col]].copy()
        p["date"] = p["date"].astype(str)
        p[f"_r{i}"] = p.groupby("date")[col].rank(pct=True)
        p = p[["code", "date", f"_r{i}"]]
        merged = p if merged is None else merged.merge(p, on=["code", "date"], how="outer")

    assert merged is not None
    rank_cols = [f"_r{i}" for i in range(len(panels))]
    w = pd.Series(weights, index=rank_cols)
    merged["signal"] = (merged[rank_cols] * w).sum(axis=1, min_count=1)
    return merged[["code", "date", "signal"]].dropna(subset=["signal"])


def combined_signal(
    earnings: pd.DataFrame,
    market_cap: pd.DataFrame,
    trading_dates: list[str],
    *,
    value_weight: float = 0.25,
    avail_col: str = "avail_date",
    tie_col: str | None = None,
    yoy: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The validated tradeable signal: PEAD (YoY growth) ⊕ value (E/P), blended.

    Convenience wrapper over :func:`earnings_yoy_panel`, :func:`earnings_yield_panel`
    and :func:`blend_rank` encoding the validated recipe. Feed the result to
    :func:`swing_it.strategies.pead.pead_backtest` as ``signal_panel``. The
    validated **tradeable** configuration is a long-only, large-cap book
    (``adv_floor≈20000`` 백만원, ``long_only=True``, ``horizon=40``): IR ≈ 1.0,
    4/4 regime buckets positive, no shorting required.

    Args:
        earnings: DART rows with ``code``, ``avail_date``, ``yoy``, ``netinc``,
            and ``period`` (annual rows identified by ``period`` ending "Q4").
        market_cap: Long ``code``/``date``/``market_cap`` panel (price × shares).
        trading_dates: Trading dates to build the YoY panel over.
        value_weight: Weight on the E/P value leg (growth leg gets the rest).
            0.25 is the validated default — enough to lift regime persistence
            without diluting the growth signal's net Sharpe.
        avail_col: First-usable-date column for both legs. The default
            ``avail_date`` (filing deadline) is the published-figure path; it
            breaks the repo's as-of rule for the ~18% of periodic reports filed
            later. Pass ``"known_date"`` from
            :func:`swing_it.features.earnings_asof.asof_known_dates` to use the
            as-of rule instead (PEAD re-verification A3).
        tie_col: Passed to :func:`earnings_yoy_panel` for the growth leg — the
            column that picks between two quarters known the same day (``"period"``
            = later quarter, the as-of path's rule). ``None`` keeps the old
            unstable-sort behaviour.
        yoy: 이미 만든 ``earnings_yoy_panel(earnings.dropna(subset=["yoy"]), trading_dates,
            avail_col=avail_col, tie_col=tie_col)``.
            ``sw-pead`` 처럼 호출자가 같은 패널을 이미 가지고 있으면 넘겨서 두 번 만들지 않는다.
            ``None`` 이면 여기서 만든다(기존 동작). 다른 입력으로 만든 패널을 넘기면 결과가 달라진다.

    Returns:
        Long ``code``/``date``/``signal`` DataFrame ready for ``pead_backtest``.
    """
    if yoy is None:
        yoy = earnings_yoy_panel(earnings.dropna(subset=["yoy"]), trading_dates,
                                 avail_col=avail_col, tie_col=tie_col)
    annual = earnings[earnings["period"].astype(str).str.endswith("Q4")]
    ep = earnings_yield_panel(annual, market_cap, avail_col=avail_col)
    return blend_rank([yoy, ep], [1.0 - value_weight, value_weight], value_cols=["yoy", "ep"])


def _yoy_vec(cur: pd.Series, prior: pd.Series) -> pd.Series:
    """Vectorized YoY = (cur - prior) / |prior|; NaN where prior is 0/missing.

    Private by name but imported by the research gate runners (pead_gate,
    pead_concentrated_gate, pead_refinement, prop_feasibility) — treat it as part
    of this module's surface, not an internal detail free to delete.

    Args:
        cur: Current-period values.
        prior: Same-period-last-year values, aligned with ``cur``.

    Returns:
        YoY growth Series aligned with the inputs.
    """
    p = prior.where(prior.notna() & (prior != 0))
    return (cur - p) / p.abs()
