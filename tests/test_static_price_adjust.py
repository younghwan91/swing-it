"""price_adjust 순수 보조 함수 — 구간 나누기·주식수 as-of·짝 찾기·백조정 누적 배수·옛 ±30% 규칙. DB 없음."""

from __future__ import annotations

import numpy as np
import pandas as pd

from swing_it.price_adjust import (
    PAIR_WINDOW,
    _back_factors,
    _legacy_events,
    _pairs,
    _segments,
    _shares_asof,
    adjust_prices,
    diagnose,
)


def test_segments_split_on_code_change():
    assert _segments(np.array(["A", "A", "B", "B", "B", "C"])) == [(0, 2), (2, 5), (5, 6)]
    assert _segments(np.array(["A", "A", "A"])) == [(0, 3)]


def test_shares_asof_backward_with_dupes_and_non_positive_dropped():
    codes = np.array(["A", "A", "A", "B"], dtype=object)
    dates = np.array(["2024-01-01", "2024-01-05", "2024-01-10", "2024-01-05"], dtype=object)
    shares = pd.DataFrame({
        "code": ["A", "A", "A", "A"],
        "date": ["2024-01-03", "2024-01-08", "2024-01-08", "2024-01-09"],
        "shares_outstanding": [100, 200, 300, 0],
    })
    got = _shares_asof(codes, dates, shares)
    # 01-01: 기준일 전 → NaN, 01-05: 01-03 값, 01-10: 같은 기준일 01-08 의 마지막 행(300), 0주 행은 버린다, B: 없음
    np.testing.assert_array_equal(got, [np.nan, 100.0, 300.0, np.nan])


def test_shares_asof_without_shares_is_all_nan():
    codes = np.array(["A", "B"], dtype=object)
    dates = np.array(["2024-01-01", "2024-01-01"], dtype=object)
    assert np.isnan(_shares_asof(codes, dates, None)).all()
    empty = pd.DataFrame({"code": [], "date": [], "shares_outstanding": []})
    assert np.isnan(_shares_asof(codes, dates, empty)).all()


def test_pairs_marks_earlier_seam_and_later_event_within_window():
    n = 50
    lq = np.zeros(n)
    lq[2], lq[10], lq[40] = 0.1, -0.1, -0.1
    seam, event = _pairs(np.array([2, 10, 40]), lq, n)
    assert np.flatnonzero(seam).tolist() == [2] and np.flatnonzero(event).tolist() == [10]


def test_pairs_window_boundary():
    n = 30
    lq = np.zeros(n)
    lq[0], lq[PAIR_WINDOW] = 0.2, -0.2
    seam, event = _pairs(np.array([0, PAIR_WINDOW]), lq, n)
    assert seam[0] and event[PAIR_WINDOW]  # 정확히 창 끝은 짝이다
    lq2 = np.zeros(n)
    lq2[0], lq2[PAIR_WINDOW + 1] = 0.2, -0.2
    seam, event = _pairs(np.array([0, PAIR_WINDOW + 1]), lq2, n)
    assert not seam.any() and not event.any()


def test_pairs_requires_reciprocal_steps():
    lq = np.array([0.2, 0.0, -0.1])
    seam, event = _pairs(np.array([0, 2]), lq, 3)
    assert not seam.any() and not event.any()


def test_back_factors_multiply_all_later_factors_per_code():
    work = pd.DataFrame({"code": ["A", "A", "A", "A", "B", "B"], "_factor": [1.0, 0.5, 2.0, 1.0, 1.0, 1.0]})
    # out[i] = 같은 종목 뒤 배수의 곱: A → [0.5·2·1, 2·1, 1, 1], B 는 배수 없음
    np.testing.assert_allclose(_back_factors(work), [1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    work2 = pd.DataFrame({"code": ["A", "A", "A"], "_factor": [1.0, 1.0, 0.25]})
    np.testing.assert_allclose(_back_factors(work2), [0.25, 0.25, 1.0])


def test_legacy_events_split_with_persistence():
    close = np.array([10000.0] * 5 + [2500.0] * 5)
    assert _legacy_events(close, np.ones(10, bool)) == [(5, 0.25)]
    allowed = np.ones(10, bool)
    allowed[5] = False  # 원주가가 있는 날은 옛 규칙 후보가 아니다
    assert _legacy_events(close, allowed) == []


def test_legacy_events_rejects_spike_short_series_and_late_jump():
    spike = np.array([100.0] * 4 + [200.0] + [100.0] * 4)
    assert _legacy_events(spike, np.ones(9, bool)) == []
    assert _legacy_events(np.array([100.0, 25.0, 25.0, 25.0]), np.ones(4, bool)) == []  # n ≤ 4
    late = np.array([100.0] * 6 + [25.0] * 2)  # 뒤에 3일이 없어 유지 확인 불가
    assert _legacy_events(late, np.ones(8, bool)) == []


def test_adjust_prices_volume_divided_only_when_asked():
    closes = [80, 90, 100, 25, 26, 27, 28, 29]
    df = pd.DataFrame({"code": ["A"] * 8, "date": [f"2021-01-{i + 1:02d}" for i in range(8)],
                       "close": closes, "volume": [10] * 8})
    same = adjust_prices(df)
    assert same["volume"].tolist() == [10] * 8
    adj = adjust_prices(df, adjust_volume=True)
    assert adj["volume"].tolist() == [40.0, 40.0, 40.0, 10.0, 10.0, 10.0, 10.0, 10.0]  # 배수 0.25 로 나눈다
    assert df["close"].tolist() == closes  # 입력은 그대로


def test_adjust_prices_and_diagnose_on_empty_input():
    df = pd.DataFrame({"code": pd.Series([], dtype=object), "date": pd.Series([], dtype=object),
                       "close": pd.Series([], dtype="int64")})
    out = adjust_prices(df)
    assert out.empty and out["close"].dtype == np.float64
    ev = diagnose(df)
    assert ev.empty and list(ev.columns) == ["code", "date", "ratio", "kind"]
