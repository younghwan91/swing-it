"""검증 보조 — optimization(가짜 trial 로 optuna 없이)·sensitivity·keys·core_layers."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from swing_it.core_layers import CoreLayerMissing, core_layer
from swing_it.validation.keys import SEED, keyed_rng
from swing_it.validation.optimization import TRAIN_HI, _boot_lower, make_objective, split_stats
from swing_it.validation.sensitivity import _default_stat, _is_center, sensitivity_table


class FakeTrial:
    """optuna.Trial 의 make_objective 가 쓰는 부분만: 정수는 하한, 실수는 상한을 제안한다."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.user_attrs: dict = {}

    def suggest_int(self, name, lo, hi):
        self.calls.append(("int", name))
        return lo

    def suggest_float(self, name, lo, hi):
        self.calls.append(("float", name))
        return hi

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value


def _dates(*ds):
    return np.array(ds, dtype=object)


# --- split_stats / _boot_lower -----------------------------------------------

def test_split_stats_lo_inclusive_hi_exclusive_and_drops_nan():
    rets = np.array([0.1, 0.2, np.nan, 0.4, 0.5])
    ed = _dates("2021-12-31", "2022-01-01", "2022-01-02", "2022-06-01", "2023-01-01")
    np.testing.assert_allclose(split_stats(rets, ed, lo="2022-01-01", hi="2023-01-01"), [0.2, 0.4])
    np.testing.assert_allclose(split_stats(rets, ed), [0.1, 0.2, 0.4, 0.5])
    assert split_stats(rets, ed, lo="2030-01-01").size == 0


def test_boot_lower_small_sample_floor_and_constant_sample():
    assert _boot_lower(np.array([])) == -1.0
    assert _boot_lower(np.array([0.3, 0.3, 0.3, 0.3])) == -1.0  # 4 < 5
    assert _boot_lower(np.full(10, 0.25)) == pytest.approx(0.25)  # 모든 재표본 평균이 같다


def test_boot_lower_is_seeded():
    r = np.array([0.1, -0.2, 0.05, 0.3, -0.1, 0.2, 0.0])
    assert _boot_lower(r, seed=3) == _boot_lower(r, seed=3)
    assert _boot_lower(r, n_boot=200, seed=1) <= r.max()


# --- make_objective ----------------------------------------------------------

def test_make_objective_suggests_by_bound_type_and_fits_train_only():
    seen: list[dict] = []

    def simulate(params):
        seen.append(params)
        rets = np.array([0.25] * 6 + [9.0] * 3)  # OOS 대박 3건은 목적함수에 들어가면 안 된다
        ed = _dates(*(["2021-03-01"] * 6 + ["2022-03-01"] * 3))
        return rets, ed

    obj = make_objective(simulate, {"w": (3, 9), "s": (0.1, 0.5), "m": (1, 2.0)}, floor=5)
    trial = FakeTrial()
    val = obj(trial)
    assert seen == [{"w": 3, "s": 0.5, "m": 2.0}]
    assert trial.calls == [("int", "w"), ("float", "s"), ("float", "m")]  # 한쪽이라도 실수면 float
    assert val == pytest.approx(0.25)
    assert trial.user_attrs == {"n_train": 6, "exp_train": pytest.approx(0.25)}


def test_make_objective_below_floor_returns_monotone_penalty():
    def simulate(_params):
        return np.array([0.25] * 6), _dates(*(["2021-03-01"] * 6))

    trial = FakeTrial()
    val = make_objective(simulate, {"w": (1, 2)}, floor=10)(trial)
    assert val == pytest.approx(-1.0 + 6 / 10 * 1e-3)
    assert trial.user_attrs == {}  # 페널티 경로는 속성을 남기지 않는다


def test_make_objective_respects_train_lo():
    def simulate(_params):
        return np.array([5.0, 0.25, 0.25]), _dates("2019-01-01", "2020-01-01", "2021-01-01")

    trial = FakeTrial()
    assert TRAIN_HI == "2022-01-01"
    # 2019 건은 train_lo 앞이라 빠진다 → n = 2 (3 이면 페널티 값이 달라진다)
    pen = make_objective(simulate, {}, train_lo="2020-01-01", floor=100)(trial)
    assert pen == pytest.approx(-1.0 + 2 / 100 * 1e-3)
    val = make_objective(simulate, {}, train_lo="2020-01-01", floor=2)(trial)
    assert trial.user_attrs["n_train"] == 2 and val == -1.0  # 2건: floor 통과, 부트스트랩은 5건 미만 바닥


# --- sensitivity -------------------------------------------------------------

def test_default_stat_by_hand():
    assert _default_stat(np.array([0.2, -0.1, np.nan, 0.1])) == {
        "expectancy": pytest.approx(0.2 / 3), "n": 3, "payoff": pytest.approx(1.5)}  # 0.15 / 0.1
    empty = _default_stat(np.array([]))
    assert empty["n"] == 0 and np.isnan(empty["expectancy"]) and np.isnan(empty["payoff"])
    only_nan = _default_stat(np.array([np.nan]))
    assert only_nan["n"] == 0
    assert np.isnan(_default_stat(np.array([0.1, 0.2]))["payoff"])


@pytest.mark.parametrize("v, cv, expected", [
    (5, 5, True),
    (5, 6, False),
    (0.1, 0.1 + 1e-9, True),
    (0.1, 0.10001, False),
    (3, 3.0, True),
    ("a", "a", True),
])
def test_is_center(v, cv, expected):
    assert _is_center(v, cv) is expected


def test_sensitivity_table_values_by_hand_and_center_untouched():
    calls: list[dict] = []

    def simulate(p):
        calls.append(dict(p))
        rets = np.array([p["k"] * 0.01, -0.01, 0.02])
        return rets, _dates("2021-06-01", "2021-07-01", "2022-03-01")

    center = {"k": 2, "other": "x"}
    rows = sensitivity_table(simulate, center, {"k": [1, 2]})
    assert center == {"k": 2, "other": "x"}
    assert calls == [{"k": 1, "other": "x"}, {"k": 2, "other": "x"}]
    r2 = rows[1]
    assert (r2["param"], r2["value"], r2["is_center"]) == ("k", 2, True) and rows[0]["is_center"] is False
    # TRAIN(< 2022-01-01) = [0.02, −0.01]: 기대값 0.005, 손익비 2; OOS = [0.02]: 손익비 NaN
    assert r2["train"]["expectancy"] == pytest.approx(0.005) and r2["train"]["payoff"] == pytest.approx(2.0)
    assert r2["oos"]["n"] == 1 and r2["oos"]["expectancy"] == pytest.approx(0.02) and np.isnan(r2["oos"]["payoff"])


def test_sensitivity_table_custom_stat_and_split():
    def simulate(_p):
        return np.array([0.1, 0.2, 0.3]), _dates("2020-01-01", "2021-01-01", "2022-01-01")

    (row,) = sensitivity_table(simulate, {"a": 1}, {"a": [1]}, split="2021-01-01", stat=len)
    assert row["train"] == 1 and row["oos"] == 2


def test_sensitivity_table_empty_grid_is_empty():
    assert sensitivity_table(lambda p: (np.array([]), _dates()), {"a": 1}, {}) == []


# --- keys --------------------------------------------------------------------

def test_keyed_rng_seed_keyword_and_key_order():
    explicit = np.random.default_rng(np.random.SeedSequence(7, spawn_key=(zlib.crc32("가".encode()), 1, 2)))
    assert keyed_rng("가", 1, 2, seed=7).random() == explicit.random()
    assert SEED == 20261101
    assert keyed_rng("x", 1, 2).random() != keyed_rng("x", 2, 1).random()
    assert keyed_rng("x").random() != keyed_rng("x", seed=SEED + 1).random()


# --- core_layers -------------------------------------------------------------

def test_core_layer_returns_existing_module():
    assert core_layer("json") is json


def test_core_layer_missing_core_submodule_says_what_to_do():
    with pytest.raises(CoreLayerMissing, match="krx-quant-core") as ei:
        core_layer("krx_quant_core.no_such_layer_static_test")
    assert isinstance(ei.value, ImportError)
    assert isinstance(ei.value.__cause__, ModuleNotFoundError)


def test_core_layer_reraises_unrelated_missing_module_unchanged():
    with pytest.raises(ModuleNotFoundError) as ei:
        core_layer("no_such_top_level_pkg_static_test")
    assert not isinstance(ei.value, CoreLayerMissing)
