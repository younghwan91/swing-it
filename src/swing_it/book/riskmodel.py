"""6단계 위험모델 빌드 — 원천 대조(이음매)·패널·격자별 모델과 입력 해시 캐시. core 위험모델 층은 부를 때 import 한다.

숫자를 만드는 것은 core ``build_risk_model`` 이다. 여기는 PEAD 단계 B 가 그 함수에 넘긴 입력을 만드는 경로를 옮긴 것이고, 옮기기 전 캐시 모델과
비트 동일함을 실데이터로 확인했다(``research/logs/pead_optimizer/B_modules_parity.json``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from swing_it.book.seam import seam_guard
from swing_it.book.pool import fork_pool
from swing_it.core_layers import core_layer
from swing_it.storage import read_seam_sources

#: PO-3.3 — 두 번째 원천 근거의 이음매는 |수정 수익| 이 이 값을 넘을 때만 본다.
SECONDARY_MIN_ABS_RET = 0.3
MIN_EXPOSURE_NAMES = 30

_CTX: dict = {}


def load_guarded(con: Any, x0: Any, end: str, *,
                 secondary_min_abs_ret: float = SECONDARY_MIN_ABS_RET) -> tuple[Any, np.ndarray, dict]:
    """core ``load_risk_inputs`` 결과에 이음매 가드를 건다. ``(x, seam, info)`` — x 의 ret·close 는 가드 뒤 값이다.

    Args:
        con: 열린 DB 연결(읽기 전용).
        x0: core ``load_risk_inputs`` 결과(``codes``·``dates``·``ret``·``close`` 를 가진 데이터클래스).
        end: 원천 조회 상한(포함, ``YYYY-MM-DD``).
        secondary_min_abs_ret: 두 번째 이후 원천 근거의 이음매를 볼 |수정 수익| 하한(PO-3.3).

    Returns:
        ``(x, seam, info)`` — 가드 뒤 ``ret``·``close`` 로 바꾼 ``x0`` 사본, 이음매 마스크, 보고 사전.

    Raises:
        AssertionError: DB 가 ``end`` 뒤 날짜의 행을 돌려줬을 때(``read_seam_sources``).
    """
    raw_src, events = read_seam_sources(con, x0.codes, x0.dates, end)
    rf, cf, seam, info = seam_guard(x0.codes, x0.dates, x0.ret, x0.close, raw_src, events, secondary_min_abs_ret=secondary_min_abs_ret)
    return dataclasses.replace(x0, ret=rf, close=cf), seam, info


def exposures(x: Any, raw: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """스타일 원값 → 날짜별 시총 가중 표준화 노출. 유효 종목 30개 미만인 날은 NaN, 그 밖의 유효 종목 결측은 0.

    Args:
        x: core 위험모델 입력(``cap`` 을 읽는다).
        raw: 스타일 이름 → 원값 패널 ``code × date``.
        mask: 유효 종목 불리언 패널.

    Returns:
        스타일 이름 → 표준화 노출 패널.

    Raises:
        CoreLayerMissing: core ``risk.factor_model`` 레이어가 없을 때.
    """
    standardize = core_layer("krx_quant_core.risk.factor_model").standardize
    out = {}
    for k, v in raw.items():
        e = np.full_like(v, np.nan)
        for t in range(v.shape[1]):
            m = mask[:, t]
            if m.sum() < MIN_EXPOSURE_NAMES:
                continue
            col = standardize(v[:, t], x.cap[:, t], m)
            col[m & ~np.isfinite(col)] = 0.0
            e[:, t] = col
        out[k] = e
    return out


def build_panels(x: Any) -> dict[str, Any]:
    """:func:`build_models` 입력 묶음. 업종이 처음 나오는 날(``first``)부터 자른다. 마스크 = 업종 있음 ∧ 시총 > 0 ∧ 종가 유한.

    Args:
        x: core 위험모델 입력(가드 뒤, ``ret``·``cap``·``close``·``sector``·``dates``).

    Returns:
        ``R``·``cap``·``msk``·``lab``·``Xs``(스타일 → 노출)·``dates``·``first``·``raw`` 사전.

    Raises:
        CoreLayerMissing: core ``data.risk_inputs``·``risk.factor_model`` 레이어가 없을 때.
    """
    style_panels = core_layer("krx_quant_core.data.risk_inputs").style_panels
    sector = x.sector
    has_sec = np.not_equal(sector, None).astype(bool)      # 객체 배열 칸별. NaN 은 None 이 아니다(옛 ``s is not None`` 과 같다)
    mask = has_sec & np.isfinite(x.cap) & (x.cap > 0) & np.isfinite(x.close)
    raw = style_panels(x)
    xall = exposures(x, raw, mask)
    first = int(np.argmax(has_sec.any(axis=0)))
    sl = slice(first, None)
    return {"R": x.ret[:, sl], "cap": x.cap[:, sl], "msk": mask[:, sl], "lab": sector[:, sl],
            "Xs": {k: v[:, sl] for k, v in xall.items()}, "dates": x.dates[sl], "first": first, "raw": raw}


def _hash_array(h: Any, arr: np.ndarray) -> None:
    """배열의 모양·dtype·바이트를 해시에 넣는다. 객체 배열은 범주 코드와 고유값 문자열로 바꿔 넣는다.

    Args:
        h: ``hashlib`` 해시 객체(제자리에서 갱신).
        arr: 넣을 배열.
    """
    arr = np.asarray(arr)
    h.update(f"{arr.shape}".encode())
    if arr.dtype == object:
        codes, uniques = pd.factorize(arr.ravel(), use_na_sentinel=True)
        h.update(json.dumps([str(u) for u in uniques]).encode())
        arr = codes
    h.update(str(arr.dtype).encode())
    h.update(np.ascontiguousarray(arr))


def model_key(c: dict, need: Iterable[int], *, vra: "float | None" = None, shrink: float = 0.3) -> str:
    """모델을 정하는 입력 전부의 해시 — 격자·설정·수익·시총·마스크·업종·노출. 다른 항목(날짜 표시 등)은 보지 않는다.

    Args:
        c: :func:`build_panels` 묶음.
        need: 모델을 만들 열 번호.
        vra: 고유 분산 VRA 반감기(``None`` = 끔).
        shrink: 고유 분산 수축.

    Returns:
        SHA-256 앞 16자.
    """
    h = hashlib.sha256()
    h.update(json.dumps({"need": sorted(int(t) for t in need), "vra": vra, "shrink": shrink}).encode())
    for k in ("R", "cap", "msk", "lab"):
        _hash_array(h, c[k])
    for k in sorted(c["Xs"]):
        h.update(k.encode())
        _hash_array(h, c["Xs"][k])
    return h.hexdigest()[:16]


def _set_ctx(job: dict) -> None:
    """작업자 초기화. 부모에서는 부르지 않는다.

    Args:
        job: 작업자 전역에 놓을 패널·설정 묶음.
    """
    global _CTX
    _CTX = job


def _build(a: int) -> tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]]:
    """작업자 한 건 — 열 ``a`` 의 core 위험모델을 만든다(작업자 전역 ``_CTX`` 를 읽는다).

    Args:
        a: 기준 열 번호.

    Returns:
        ``(a, (행 번호, X, F, D, 팩터 이름))``.

    Raises:
        CoreLayerMissing: core ``risk.factor_model`` 레이어가 없을 때.
    """
    build_risk_model = core_layer("krx_quant_core.risk.factor_model").build_risk_model
    c = _CTX
    m = build_risk_model(c["R"], c["Xs"], c["lab"], c["cap"], c["msk"], a, codes=np.arange(c["R"].shape[0]),
                         spec_shrink=c["shrink"], spec_vra_half_life=c["vra"])
    return a, (m.codes.astype(int), m.X, m.F, m.D, list(m.names))


def build_models(c: dict, need: Iterable[int], workers: int, path: Path | str, log: Callable[[str], None], *,
                 vra: float | None = None, shrink: float = 0.3) -> dict:
    """격자일마다 ``t → (행 번호, X, F, D, 이름)`` 일 단위 모델. 캐시 파일은 ``<path 이름>_in<입력 해시>`` 다.

    옛 구현(``pead_optimizer_po3.build_models``)은 경로가 있으면 설정을 안 보고 읽었다 — 다른 ``shrink`` 로 불러도 옛 모델을 돌려줬다.
    입력 해시는 core 코드를 모른다. core 판이 바뀌면 경로에 그 판을 적는다(``pead_optimizer_b.model_cache_name``).

    Args:
        c: :func:`build_panels` 묶음.
        need: 모델을 만들 열 번호.
        workers: 포크 작업자 수.
        path: 캐시 파일 경로(이름에 입력 해시를 붙인다).
        log: 진행 메시지 출력 함수.
        vra: 고유 분산 VRA 반감기(``None`` = 끔).
        shrink: 고유 분산 수축.

    Returns:
        열 번호 → ``(행 번호, X, F, D, 팩터 이름)``.

    Raises:
        CoreLayerMissing: 캐시가 없어 빌드하는데 core ``risk.factor_model`` 레이어가 없을 때.
    """
    path = Path(path)
    keyed = path.with_name(f"{path.stem}_in{model_key(c, need, vra=vra, shrink=shrink)}{path.suffix}")
    if keyed.exists():
        with keyed.open("rb") as f:
            return pickle.load(f)
    job = {**{k: c[k] for k in ("R", "Xs", "lab", "cap", "msk")}, "vra": vra, "shrink": shrink}
    with fork_pool(workers, _set_ctx, (job,)) as pool:
        models = dict(pool.imap_unordered(_build, need, chunksize=2))
    _dump_atomic(models, keyed)
    log(f"  모델 {len(models)}개 → {keyed.name}")
    return models


def _dump_atomic(obj: Any, path: Path) -> None:
    """``path`` 옆 임시 파일에 피클로 쓰고 ``os.replace`` 로 옮긴다. 중단돼도 최종 경로에 잘린 파일이 남지 않는다.

    최종 경로에 바로 쓰면 중단된 쓰기가 잘린 파일을 남기고, :func:`build_models` 의 ``exists()`` 가 그것을 캐시로 읽어
    이후 실행이 모두 실패한다.

    Args:
        obj: 저장할 객체.
        path: 최종 경로.
    """
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            pickle.dump(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def as_risk_model(models: dict, t: int) -> tuple[Any, np.ndarray]:
    """튜플 모델 → core ``RiskModel`` 과 행 번호. 최적화기·검증이 받는 모양이다.

    Args:
        models: 열 번호 → ``(행 번호, X, F, D, 팩터 이름)``.
        t: 꺼낼 열 번호.

    Returns:
        ``(core RiskModel, 행 번호)``.

    Raises:
        KeyError: ``t`` 가 ``models`` 에 없을 때.
        CoreLayerMissing: core ``risk.factor_model`` 레이어가 없을 때.
    """
    idx, X, F, D, names = models[t]
    return core_layer("krx_quant_core.risk.factor_model").RiskModel(codes=idx, names=names, X=X, F=F, D=D), idx
