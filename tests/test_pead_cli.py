"""``sw-pead`` CLI — DB 를 가짜로 바꿔 인자 배선과 출력만 본다(DB·네트워크 불요)."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from swing_it import storage
from swing_it.strategies import pead


class _Con:
    def close(self) -> None:
        pass


def _data(n_days=400, n_codes=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days).strftime("%Y-%m-%d").tolist()
    codes = [f"{i:06d}" for i in range(n_codes)]
    prows, erows = [], []
    for i, c in enumerate(codes):
        rank = i / (n_codes - 1)
        price = 1000 * np.cumprod(1 + 0.002 * (rank - 0.5) + rng.normal(0, 0.01, n_days))
        for d, p in zip(dates, price):
            prows.append({"code": c, "date": d, "close": p, "trade_value": 100000.0})
        erows.append({"code": c, "period": "2019Q3", "avail_date": "20191201", "yoy": rank})
    return pd.DataFrame(prows), pd.DataFrame(erows)


def _periodic(codes, late_from: int) -> pd.DataFrame:
    """정기보고서 접수일 — 신호가 강한 종목(late_from 번째부터)은 2020-09 에야 접수됐다."""
    return pd.DataFrame([
        {"code": c, "period": "2019Q3", "per": "2020-09-01" if i >= late_from else "2019-11-29"}
        for i, c in enumerate(codes)])


def _run(monkeypatch, tmp_path, argv, *, periodic=None):
    prices, earnings = _data()
    csv = tmp_path / "earnings.csv"
    earnings.to_csv(csv, index=False)
    calls: list[str] = []

    def fake_periodic(con, until):
        calls.append(until)
        return periodic.copy()

    monkeypatch.setattr(storage, "db_default", lambda: "fake")
    monkeypatch.setattr(storage, "connect", lambda db: _Con())
    monkeypatch.setattr(storage, "read_prices", lambda con, **kw: prices.copy())
    monkeypatch.setattr(storage, "read_periodic_filings", fake_periodic)
    monkeypatch.setattr(sys, "argv", ["sw-pead", "--earnings-csv", str(csv), "--no-value", *argv])
    assert pead.main() == 0
    return calls


def _spy_staggered(monkeypatch) -> dict:
    seen: dict = {}
    orig = pead.staggered_backtest

    def spy(*a, **k):
        seen.update(k)
        return orig(*a, **k)

    monkeypatch.setattr(pead, "staggered_backtest", spy)
    return seen


def test_default_run_keeps_published_conventions(monkeypatch, tmp_path, capsys):
    seen = _spy_staggered(monkeypatch)
    calls = _run(monkeypatch, tmp_path, ["--staggered"])
    assert seen["entry_lag"] == 0
    assert calls == []   # --earnings-asof 없이는 정기보고서를 읽지 않는다
    assert "리밸런스" in capsys.readouterr().out


def test_entry_lag_is_passed_to_the_staggered_backtest(monkeypatch, tmp_path):
    seen = _spy_staggered(monkeypatch)
    _run(monkeypatch, tmp_path, ["--staggered", "--entry-lag", "1"])
    assert seen["entry_lag"] == 1


@pytest.mark.parametrize("argv", [["--entry-lag", "1"], ["--staggered", "--market-neutral", "--entry-lag", "1"],
                                  ["--staggered", "--entry-lag", "-1"]])
def test_entry_lag_outside_the_staggered_long_only_path_is_refused(monkeypatch, tmp_path, argv):
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, argv)


def test_earnings_asof_reads_filings_and_changes_the_signal_timeline(monkeypatch, tmp_path, capsys):
    prices, _ = _data()
    periodic = _periodic(sorted(prices["code"].unique()), late_from=30)
    _run(monkeypatch, tmp_path, ["--staggered"])
    out_default = capsys.readouterr().out
    calls = _run(monkeypatch, tmp_path, ["--staggered", "--earnings-asof"], periodic=periodic)
    out_asof = capsys.readouterr().out
    assert len(calls) == 1   # 정기보고서를 가격과 같은 상한(--end)까지 읽는다
    # 강한 종목의 신호가 2020-09 접수일 다음 날까지 늦춰지므로 초기 트랜치 구성이 달라진다.
    assert out_asof != out_default


def test_staggered_output_is_labelled_as_before_costs(monkeypatch, tmp_path, capsys):
    """감사 부록 A4: 스태거드 엔진은 비용을 떼지 않는다(net == gross). 출력이 순수익처럼 읽히면 안 된다."""
    _run(monkeypatch, tmp_path, ["--staggered"])
    out = capsys.readouterr().out
    assert pead.STAGGERED_COST_LABEL == "비용 미차감(무비용)"
    assert "비용 미차감" in out.splitlines()[0]   # 첫 줄(형태 표시)에 붙는다
    assert "net = gross" in out


def test_cost_charged_path_carries_no_before_costs_label(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path, [])   # 롱온리 집중 — 측정 회전율 × 편도 0.18% 를 뗀다
    assert "비용 미차감" not in capsys.readouterr().out


def test_empty_price_table_exits_with_directions(monkeypatch, tmp_path):
    """처음 써 보는 사람의 빈 SQLite. pandas 의 병합 오류 대신 무엇을 지정할지 말한다. DSN 은 찍지 않는다."""
    csv = tmp_path / "earnings.csv"
    _data()[1].to_csv(csv, index=False)
    monkeypatch.setattr(storage, "connect", lambda db: _Con())
    monkeypatch.setattr(storage, "read_prices", lambda con, **kw: pd.DataFrame(
        columns=["code", "date", "close", "trade_value"]))
    monkeypatch.setattr(sys, "argv", ["sw-pead", "--db", "postgresql://u:pw@h/d", "--earnings-csv", str(csv), "--no-value"])
    with pytest.raises(SystemExit, match="KR_QUANT_DB") as e:
        pead.main()
    assert "pw@h" not in str(e.value)
