"""R-멀티플 분포 진단(swing_it.diagnostics.r_distribution) — 경계·빈 입력·손 계산."""

from __future__ import annotations

import numpy as np
import pytest

from swing_it.diagnostics.r_distribution import (
    conviction_analysis,
    dist_shape,
    hold_curve,
    r_multiples,
    selection_curve,
)


def test_r_multiples_empty_and_list_input():
    assert r_multiples(np.array([]), 0.1).size == 0
    np.testing.assert_allclose(r_multiples([0.2, -0.1], 0.05), [4.0, -2.0])  # 리스트도 받는다


def test_dist_shape_all_winners():
    d = dist_shape(np.array([1.0, 2.0, 3.0]))
    assert d["n"] == 3 and d["win_rate"] == 1.0 and d["expectancy_R"] == pytest.approx(2.0)
    assert np.isnan(d["payoff"])  # 패가 없으면 손익비 없음
    assert d["avg_loss_R"] == 0.0 and d["pos_mass"] == pytest.approx(6.0)
    assert d["skew"] == pytest.approx(0.0, abs=1e-12)  # 대칭
    assert d["left_tail_share"] == 0.0
    assert d["right_tail"][3.0] == {"freq": pytest.approx(1 / 3), "share": pytest.approx(0.5)}  # 3/6
    assert d["right_tail"][5.0] == {"freq": 0.0, "share": 0.0}


def test_dist_shape_constant_sample_has_nan_skew():
    d = dist_shape(np.array([1.0, 1.0, 1.0]))
    assert np.isnan(d["skew"]) and d["expectancy_R"] == 1.0


def test_dist_shape_left_tail_is_inclusive():
    d = dist_shape(np.array([-0.9, -0.5, 1.0]), left_tail=-0.9)
    assert d["left_tail_share"] == pytest.approx(1 / 3)
    assert d["left_tail"] == -0.9
    assert d["payoff"] == pytest.approx(1.0 / 0.7)  # 승 1.0 / |평균 패 −0.7|
    assert d["avg_loss_R"] == pytest.approx(-0.7)


def test_dist_shape_all_losers_has_zero_tail_share_not_nan():
    d = dist_shape(np.array([-1.0, -0.5]), right_tails=(2.0,))
    assert d["pos_mass"] == 0.0 and d["win_rate"] == 0.0
    assert d["right_tail"] == {2.0: {"freq": 0.0, "share": 0.0}}
    assert np.isnan(d["payoff"])


def test_dist_shape_drops_non_finite():
    d = dist_shape(np.array([np.nan, np.inf, 2.0, -1.0]))
    assert d["n"] == 2 and d["expectancy_R"] == pytest.approx(0.5)


def test_selection_curve_empty_input_rows():
    rows = selection_curve(np.array([]), np.array([]), fracs=(1.0, 0.5))
    assert [r["n"] for r in rows] == [0, 0]
    for r in rows:
        assert np.isnan(r["expectancy_R"]) and np.isnan(r["win_rate"]) and np.isnan(r["tail_freq"])
        assert r["tail_share"] == 0.0 and np.isnan(r["payoff"])


def test_selection_curve_top_k_by_feature_and_min_n_floor():
    R = np.arange(1.0, 11.0)
    rows = selection_curve(R, R.copy(), fracs=(1.0, 0.5, 0.1), tail=10.0, min_n=5)
    assert [r["n"] for r in rows] == [10, 5, 5]  # 10% → 1 이지만 min_n 5 로 올린다
    assert rows[0]["expectancy_R"] == pytest.approx(5.5)
    assert rows[1]["expectancy_R"] == pytest.approx(8.0)  # 상위 10,9,8,7,6
    assert rows[1]["tail_freq"] == pytest.approx(0.2) and rows[1]["tail_share"] == pytest.approx(10 / 40)
    assert rows[2]["frac"] == 0.1


def test_selection_curve_k_capped_by_sample_and_nan_feature_dropped():
    R = np.array([1.0, -1.0, 2.0, 5.0])
    feat = np.array([0.1, 0.2, np.nan, 0.3])
    (row,) = selection_curve(R, feat, fracs=(1.0,), min_n=5)
    assert row["n"] == 3  # NaN 피처 행이 빠지고, min_n 은 표본 수를 넘지 않는다
    assert row["expectancy_R"] == pytest.approx(5.0 / 3)
    assert row["payoff"] == pytest.approx(3.0)  # 평균 승 (1+5)/2 / |−1|


def test_conviction_analysis_reversed_oos_is_unstable():
    f = np.arange(25.0)
    feature = np.r_[f, f]
    R = np.r_[f, -f]  # TRAIN 은 단조 증가, OOS 는 반대
    entry = np.array(["2021-06-01"] * 25 + ["2023-06-01"] * 25)
    out = conviction_analysis(feature, R, entry, train_hi="2022-01-01", nq=5, min_per_q=5)
    assert out["train_monotonic"] is True and out["oos_monotonic"] is False
    assert out["verdict"] == "unstable"
    assert [q["n"] for q in out["train"]] == [5, 5, 5, 5, 5]


def test_hold_curve_sorts_holds_and_handles_empty_and_reason():
    res = {20: {"R": [1.0, np.nan, -1.0, 4.0], "reason": [0, 1, 0, 2]}, 5: {"R": []}}
    rows = hold_curve(res, right_tails=(3.0, 5.0), top_frac=0.10)
    assert [r["hold"] for r in rows] == [5, 20]
    empty, full = rows
    assert np.isnan(empty["expectancy_R"]) and empty["top_share"] == 0.0
    assert np.isnan(empty["freq_ge_3R"]) and "time_exit_share" not in empty
    assert full["expectancy_R"] == pytest.approx(4.0 / 3)
    assert full["top_share"] == pytest.approx(0.8)  # 상위 max(1, int(0.3)) = 1개 4.0 / 양수 질량 5.0
    assert full["freq_ge_3R"] == pytest.approx(1 / 3) and full["freq_ge_5R"] == 0.0
    assert full["time_exit_share"] == pytest.approx(2 / 3)  # NaN 행의 사유(1)는 빠진다 → [0, 0, 2]
