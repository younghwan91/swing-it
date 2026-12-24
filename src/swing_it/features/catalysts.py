"""공시 촉매 — DART 접수 목록을 "호재 사건" 으로 바꾼다 (스윙 1호 가설의 뉴스 축).

**왜 DART 인가.** 이 저장소에 쓸 수 있는 뉴스 이력은 DB(``news_articles``·``news_judgments``)가
2026-09 부터 한 달뿐이고, 토스 기사 아카이브(daytrade-it)는 LLM 판정이 없다. 반면 scalp-it 이
모아 둔 DART 접수 목록은 **2016-09 부터 10년**이고 보고서 이름이 사건 종류를 말해 준다.
뉴스의 "무슨 일이 있었나" 를 공짜로, 시점 안전하게 얻는 유일한 장기 원천이다.

**분류는 ``material_type`` 이 아니라 ``report_nm`` 패턴으로 한다.** scalp-it 의 material_type 은
넓다 — ``주주환원`` 에 자기주식 *처분*·배당 기준일이, ``기술_인허가`` 에 가족친화인증이, ``시설투자`` 에
유형자산 *양도* 가 섞여 있다(2026-10-08 실측). 호재 방향이 분명한 보고서만 이름으로 고른다.

**시점:** 원천에는 접수일(``rcept_dt``)만 있고 시각이 없다. 그래서 사건일은 "접수일 이후 첫 거래일"
이고, 그날 종가까지의 정보로 판단해 **다음 거래일 시가**에 산다(전략 쪽 규약). 장중 공시엔 늦고
장후 공시엔 정시다 — 엣지를 과소평가하는 방향의 보수성이다.

순수 함수(+ sqlite 파일 리더 하나). kr_quant DB 는 건드리지 않는다 — 그건 :mod:`swing_it.storage` 몫이다.
"""

from __future__ import annotations

import os
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path

import pandas as pd

from swing_it.settings import load_settings

#: scalp-it 이 쌓는 DART 사본. ``SWING_DART_DBS`` (os.pathsep 구분)로 덮어쓴다.
DEFAULT_DART_DBS = tuple(
    str(Path.home() / "git" / "scalp-it" / "data" / name)
    for name in ("dart_full.db", "dart_2024.db", "dart.db")
)

#: 호재 촉매 가족 → (포함 패턴 중 하나, 제외 패턴 전부 미포함). 사전등록 2026-10-08 — 바꾸면 새 가설이다.
CATALYST_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "supply_contract": (("단일판매ㆍ공급계약체결",), ("해지",)),
    "buyback": (("자기주식취득결정", "자기주식취득신탁계약체결결정", "주식소각결정"), ("처분",)),
    "capex": (("신규시설투자등",), ()),
}

_CORRECTION_PREFIX = "[기재정정]"


def dart_db_paths() -> list[str]:
    """읽을 DART 사본 sqlite 경로 목록.

    ``SWING_DART_DBS`` 환경변수(os.pathsep 구분)가 있으면 그것을, 없으면 :data:`DEFAULT_DART_DBS` 를 쓴다.

    Returns:
        빈 문자열을 뺀 경로 목록. 파일이 실제로 있는지는 보지 않는다.
    """
    env = load_settings().swing_dart_dbs
    return [p for p in (env.split(os.pathsep) if env else DEFAULT_DART_DBS) if p]


def read_dart(paths: "list[str] | None" = None, *, start: "str | None" = None,
              end: "str | None" = None) -> pd.DataFrame:
    """DART 사본 sqlite 들을 합쳐 읽는다. 없는 파일은 경고하고 건너뛰고, 같은 ``rcept_no`` 는 하나만 남긴다.

    반환 열: ``rcept_no``·``rcept_dt``(Timestamp)·``code``·``report_nm``·``material_type``·``is_correction``.
    ``start``/``end`` 는 ``YYYY-MM-DD`` (포함).

    Args:
        paths: 읽을 sqlite 경로들. ``None``·빈 목록이면 :func:`dart_db_paths`.
        start: 접수일 하한(``YYYY-MM-DD``, 포함). ``None`` 은 제한 없음.
        end: 접수일 상한(``YYYY-MM-DD``, 포함). ``None`` 은 제한 없음.

    Returns:
        위 열을 가진 DataFrame(``rcept_dt``·``code`` 순 정렬). 읽은 파일이 없으면 열만 있는 빈 프레임.
    """
    frames = []
    for path in paths or dart_db_paths():
        if not Path(path).exists():
            warnings.warn(f"DART 사본이 없다: {path} — 그 파일의 공시는 빠진다", RuntimeWarning, stacklevel=2)
            continue
        # `with sqlite3.connect(...)` 는 트랜잭션만 끝내고 연결은 열어 둔다 — closing 으로 닫는다(#26 L5).
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as con:
            frames.append(pd.read_sql_query(
                "SELECT rcept_no, rcept_dt, code, report_nm, material_type, is_correction "
                "FROM disclosures", con))
    cols = ["rcept_no", "rcept_dt", "code", "report_nm", "material_type", "is_correction"]
    if not frames:
        return pd.DataFrame(columns=cols)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("rcept_no", keep="last")
    df["rcept_dt"] = pd.to_datetime(df["rcept_dt"], format="%Y%m%d", errors="coerce")
    if n_bad := int(df["rcept_dt"].isna().sum()):
        warnings.warn(f"접수일을 못 읽는 공시 {n_bad}건을 버린다", RuntimeWarning, stacklevel=2)
    df = df.dropna(subset=["rcept_dt", "code"])
    if start is not None:
        df = df[df["rcept_dt"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["rcept_dt"] <= pd.Timestamp(end)]
    df["is_correction"] = df["is_correction"].fillna(0).astype(int)
    return df[cols].sort_values(["rcept_dt", "code"]).reset_index(drop=True)


def classify_catalyst(report_nm: "str | None") -> "str | None":
    """보고서 이름 → 촉매 가족(호재만). 정정 공시·해당 없음은 ``None``.

    Args:
        report_nm: DART 보고서 이름. ``None``·빈 문자열이면 ``None``.

    Returns:
        :data:`CATALYST_RULES` 의 가족 이름(처음 맞는 것), 없으면 ``None``.
    """
    if not report_nm or report_nm.startswith(_CORRECTION_PREFIX):
        return None
    for family, (include, exclude) in CATALYST_RULES.items():
        if any(p in report_nm for p in include) and not any(x in report_nm for x in exclude):
            return family
    return None


def catalyst_events(dart: pd.DataFrame) -> pd.DataFrame:
    """DART 접수 목록 → 호재 사건 ``code``·``rcept_dt``·``family``·``report_nm`` (정정 제외).

    Args:
        dart: :func:`read_dart` 결과(``code``·``rcept_dt``·``report_nm``·``is_correction`` 열).

    Returns:
        호재로 분류된 행만 담은 DataFrame. 입력이 비면 열만 있는 빈 프레임.
    """
    if dart.empty:
        return pd.DataFrame(columns=["code", "rcept_dt", "family", "report_nm"])
    fam = dart["report_nm"].map(classify_catalyst)
    keep = fam.notna() & (dart["is_correction"] == 0)
    out = dart.loc[keep, ["code", "rcept_dt", "report_nm"]].copy()
    out.insert(2, "family", fam[keep].to_numpy())
    return out.reset_index(drop=True)


def align_to_trading_days(events: pd.DataFrame, trading_days: "pd.DatetimeIndex") -> pd.DataFrame:
    """``event_day`` = 접수일 **이후(같은 날 포함) 첫 거래일**. 거래일 밖(첫 거래일 앞·마지막 거래일 뒤)은 버린다.

    같은 종목·같은 사건일에 여러 공시가 있으면 한 행으로 합친다(``family`` 는 정렬된 가족명들을 ``+`` 로).

    Args:
        events: :func:`catalyst_events` 결과(``code``·``rcept_dt``·``family`` 열).
        trading_days: 거래일. 정렬되지 않아도 된다(안에서 정렬한다).

    Returns:
        ``code``·``event_day``·``family``·``n_filings`` DataFrame. 사건이나 거래일이 없으면 열만 있는 빈 프레임.
    """
    days = pd.DatetimeIndex(sorted(trading_days))
    if events.empty or len(days) == 0:
        return pd.DataFrame(columns=["code", "event_day", "family", "n_filings"])
    rcept = pd.DatetimeIndex(events["rcept_dt"])
    pos = days.searchsorted(rcept, side="left")
    ok = (pos < len(days)) & (rcept >= days[0])  # 앞쪽을 안 자르면 달력 이전 접수가 전부 첫 거래일 사건이 된다
    ev = events.loc[ok].copy()
    ev["event_day"] = days[pos[ok]]
    agg = (ev.groupby(["code", "event_day"])
             .agg(family=("family", lambda s: "+".join(sorted(set(s)))),
                  n_filings=("family", "size"))
             .reset_index())
    return agg
